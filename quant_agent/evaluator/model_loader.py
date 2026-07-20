"""推理阶段模型加载 — 兼容 bnb_nf4 等已量化产物."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _read_model_config(model_path: str) -> dict:
    config_path = Path(model_path) / "config.json"
    if not config_path.exists():
        return {}
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)


def is_bnb_quantized(model_path: str) -> bool:
    """检查是否为 bitsandbytes 4bit/8bit 量化模型."""
    qc = _read_model_config(model_path).get("quantization_config") or {}
    return bool(qc.get("load_in_4bit") or qc.get("load_in_8bit"))


def is_atomic_packed(model_path: str) -> bool:
    from ..atomic.packed_linear import is_packed_atomic_dir
    return is_packed_atomic_dir(model_path)


def load_causal_lm_for_inference(model_path: str, device: str = "auto"):
    """加载 CausalLM 用于评测/推理.

    bnb 4bit 模型禁止 CPU/disk offload，必须整块放在单张 GPU 上。
    """
    import torch
    from transformers import AutoModelForCausalLM
    from ..atomic.kv_cache import KVLayerRuntimeConfig, attach_quantized_kv_cache
    from ..atomic.packed_linear import load_packed_adapters, read_packed_manifest

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    kwargs: dict = {"trust_remote_code": True}

    load_path = model_path
    if is_atomic_packed(model_path):
        manifest = read_packed_manifest(model_path)
        load_path = manifest["base_model_path"]
        logger.info("Loading atomic packed base model from %s", load_path)

    packed_mode = is_atomic_packed(model_path)

    if is_bnb_quantized(load_path):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"BnB quantized model requires CUDA: {load_path}"
            )
        kwargs["device_map"] = {"": 0}
        logger.info("Loading BnB quantized model on cuda:0 (no CPU offload)")
    elif packed_mode:
        kwargs["torch_dtype"] = torch.float16
    elif device == "auto":
        if torch.cuda.is_available():
            kwargs["torch_dtype"] = torch.float16
            kwargs["device_map"] = "auto"
        else:
            kwargs["torch_dtype"] = torch.float16
    elif device == "cpu" or not torch.cuda.is_available():
        kwargs["torch_dtype"] = torch.float16
    else:
        kwargs["torch_dtype"] = torch.float16
        kwargs["device_map"] = device

    model = AutoModelForCausalLM.from_pretrained(load_path, **kwargs)
    if packed_mode:
        model = load_packed_adapters(model, model_path)
        kv_runtime = manifest.get("kv_runtime") or {}
        if kv_runtime:
            layer_configs = {
                int(layer_idx): KVLayerRuntimeConfig(
                    kv_bits=cfg.get("kv_bits", 16),
                    kv_granularity=cfg.get("kv_granularity", "per_head"),
                )
                for layer_idx, cfg in kv_runtime.items()
            }
            model = attach_quantized_kv_cache(model, layer_configs)
        target_device = "cpu"
        if device == "auto" and torch.cuda.is_available():
            target_device = "cuda"
        elif device not in ("auto", "cpu") and torch.cuda.is_available():
            target_device = device
        if target_device != "cpu":
            model = model.to(target_device)
    return model


def dequantize_atomic_to_dense(model):
    """Replace every PackedLinearAdapter with a dense fp16 nn.Linear.

    Same 4-bit-quantized weights (error preserved), but inference runs at full FP16
    speed instead of re-dequantizing on every forward. The packed_fake_kernel path
    is ~50-100x slower — unusable for PPL/MMLU/edge generation. This is the eval
    fast-path (matches how run_nf4_quant.py measures PPL).
    """
    import torch
    import torch.nn as nn
    from ..atomic.packed_linear import PackedLinearAdapter
    from ..atomic.ops import AtomicOps

    replaced = 0
    for name_m, module in list(model.named_modules()):
        if isinstance(module, PackedLinearAdapter):
            rows, biases = [], []
            awq_s = module.awq_scale if module.awq_scale.numel() else None
            for chunk in module.chunks:
                qw = chunk.to_quantized_weight(awq_scale=awq_s)
                rows.append(AtomicOps.dequantize(qw).float())
                if chunk.bias.numel():
                    biases.append(chunk.bias.float())
            weight = torch.cat(rows, dim=0).half()
            linear = nn.Linear(module.in_features, module.out_features, bias=len(biases) > 0)
            linear.weight.data = weight
            if biases:
                linear.bias.data = torch.cat(biases, dim=0).half()
            parent = model
            parts = name_m.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], linear)
            replaced += 1
    logger.info("Dequantized %d PackedLinearAdapter -> dense nn.Linear (fast eval path)", replaced)
    return model


def load_causal_lm_dequantized(model_path: str, device: str = "auto"):
    """Load an atomic packed model and dequantize to dense nn.Linear for fast eval."""
    import torch

    model = load_causal_lm_for_inference(model_path, device="cpu")
    model = dequantize_atomic_to_dense(model)
    model = model.half()
    if torch.cuda.is_available() and device != "cpu":
        target = "cuda" if device == "auto" else device
        model = model.to(target)
    return model
