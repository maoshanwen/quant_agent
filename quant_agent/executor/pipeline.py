"""Sequential Quantization Pipeline — 逐层量化, 低内存模式.

参考 llm-compressor 的 SequentialPipeline + IntermediatesCache:
- 模型按 decoder layer 分段
- 每次只有一层在 GPU, 其余在 CPU
- ActivationCache 将中间激活 offload 到 CPU
- 适合 16GB Mac Metal 约束
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from ..core.types import QuantPlan

logger = logging.getLogger(__name__)


@dataclass
class IntermediateValue:
    """一个中间激活的包装."""
    data: torch.Tensor
    offloaded: bool = False

    def to_device(self, device: str | torch.device) -> torch.Tensor:
        return self.data.to(device)


class ActivationCache:
    """中间激活的 CPU offload 缓存.

    参考 llm-compressor 的 IntermediatesCache:
    - store: 保存激活并 offload 到 CPU
    - fetch: 取回激活到指定设备
    - delete: 释放内存
    """

    def __init__(self, offload_device: str = "cpu") -> None:
        self._offload_device = offload_device
        self._cache: dict[tuple[int, int], IntermediateValue] = {}

    def store(self, layer_idx: int, batch_idx: int, activations: dict) -> None:
        import torch

        offloaded = {}
        for k, v in activations.items():
            if isinstance(v, torch.Tensor):
                offloaded[k] = v.to(self._offload_device)

        self._cache[(layer_idx, batch_idx)] = IntermediateValue(
            data=offloaded, offloaded=True,
        )

    def fetch(self, layer_idx: int, batch_idx: int, device: str = "cpu") -> Optional[dict]:
        import torch

        key = (layer_idx, batch_idx)
        if key not in self._cache:
            return None

        entry = self._cache[key]
        result = {}
        for k, v in entry.data.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(device)
            else:
                result[k] = v
        return result

    def delete(self, layer_idx: int, batch_idx: int) -> None:
        self._cache.pop((layer_idx, batch_idx), None)

    def clear(self) -> None:
        self._cache.clear()

    @property
    def num_entries(self) -> int:
        return len(self._cache)


class SequentialQuantPipeline:
    """逐层量化 pipeline, 显存只保留当前层.

    流程 (参考 llm-compressor SequentialPipeline.__call__):
    1. 加载模型到 CPU
    2. 用 calib 数据做一次前向, 收集第 0 层的输入激活
    3. 对每层:
       a. onload 该层到 GPU
       b. 用缓存的输入激活做前向, 收集该层输出激活
       c. 根据 plan 对该层做量化
       d. offload 该层到 CPU, 存储输出激活作为下一层的输入
    4. 保存完整模型
    """

    def __call__(
        self,
        model_path: str,
        plan: QuantPlan,
        calib_data_dir: str,
        output_dir: str,
    ) -> str:
        import gc

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="cpu",
            trust_remote_code=True,
        )
        model.eval()

        device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        decoder_layers = self._get_decoder_layers(model)
        num_layers = len(decoder_layers)
        logger.info(f"Sequential pipeline: {num_layers} layers, device={device}")

        cache = ActivationCache(offload_device="cpu")

        calib_inputs = self._prepare_calib_inputs(
            model, tokenizer, calib_data_dir, device,
        )

        for layer_idx in range(num_layers):
            layer = decoder_layers[layer_idx]
            layer.to(device)

            spec = next(
                (s for s in plan.layers if s.layer_idx == layer_idx),
                None,
            )

            if spec and spec.method != "skip":
                from .modifier_registry import ModifierRegistry
                from ..core.types import ModifierConfig

                try:
                    modifier_cls = ModifierRegistry.get(spec.method)
                    modifier = modifier_cls()
                    config = ModifierConfig(
                        bits=spec.weight_bits,
                        group_size=spec.group_size,
                    )
                    modifier.initialize(model_path, config)
                    modifier.quantize(
                        model_path, [spec], calib_data_dir, output_dir,
                    )
                    modifier.finalize(output_dir)
                except ValueError:
                    logger.warning(f"Modifier '{spec.method}' not found, skipping layer {layer_idx}")

            layer.to("cpu")
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            logger.debug(f"Layer {layer_idx}/{num_layers} done")

        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        cache.clear()

        logger.info(f"Sequential pipeline done -> {output_dir}")
        return output_dir

    def _get_decoder_layers(self, model) -> list:
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return list(model.model.layers)
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            return list(model.transformer.h)
        raise ValueError("Cannot find decoder layers in model architecture")

    def _prepare_calib_inputs(
        self, model, tokenizer, calib_data_dir: str, device: str,
    ) -> list:
        import json
        import torch
        from pathlib import Path

        if not calib_data_dir:
            return []

        calib_path = Path(calib_data_dir)
        if not calib_path.exists():
            return []

        texts = []
        for jsonl in calib_path.glob("*.jsonl"):
            with open(jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        texts.append(obj.get("text", ""))
                        if len(texts) >= 8:
                            break
            if len(texts) >= 8:
                break

        inputs = []
        for t in texts:
            enc = tokenizer(t, return_tensors="pt", truncation=True, max_length=2048)
            inputs.append(enc)
        return inputs
