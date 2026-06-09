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


def load_causal_lm_for_inference(model_path: str, device: str = "auto"):
    """加载 CausalLM 用于评测/推理.

    bnb 4bit 模型禁止 CPU/disk offload，必须整块放在单张 GPU 上。
    """
    import torch
    from transformers import AutoModelForCausalLM

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    kwargs: dict = {"trust_remote_code": True}

    if is_bnb_quantized(model_path):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"BnB quantized model requires CUDA: {model_path}"
            )
        kwargs["device_map"] = {"": 0}
        logger.info("Loading BnB quantized model on cuda:0 (no CPU offload)")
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

    return AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
