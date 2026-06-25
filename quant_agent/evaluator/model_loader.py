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
