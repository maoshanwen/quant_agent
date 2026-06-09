"""SmoothQuant Modifier — 激活平滑 + 权重量化联合.

将激活的 outlier 转移到权重上, 再做 W8A8:
  Y = (X @ diag(s)^-1) @ (diag(s) @ W)
激活和权重都更易量化。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..modifier_base import QuantModifier

if TYPE_CHECKING:
    from ...core.types import ModifierConfig, LayerQuantSpec

logger = logging.getLogger(__name__)


class SmoothQuantModifier(QuantModifier):
    name = "smoothquant"
    requires_calibration = True
    requires_gpu = True

    def initialize(self, model_path: str, config: ModifierConfig) -> None:
        self._model_path = model_path
        self._config = config

    def quantize(
        self,
        model_path: str,
        layer_specs: list[LayerQuantSpec],
        calib_data_dir: str,
        output_dir: str,
    ) -> str:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        config = self._config if hasattr(self, "_config") else None
        alpha = config.smoothing_alpha if config else 0.5

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, trust_remote_code=True,
        )
        calib_data = _load_calib_texts(calib_data_dir, tokenizer, max_samples=64)
        if not calib_data:
            raise ValueError("SmoothQuant requires calibration data, but calib_data_dir is empty or missing.")

        act_scales = _collect_activation_scales(model, tokenizer, calib_data)

        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if name not in act_scales:
                continue
            scale = act_scales[name]
            w_scale = module.weight.abs().max(dim=0).values
            smooth = (scale.pow(alpha) / w_scale.pow(1 - alpha)).clamp(min=1e-5)
            module.weight.data = module.weight.data * smooth.unsqueeze(0)

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                w = module.weight.data
                scale = w.abs().max() / 127
                module.weight.data = torch.round(w / scale).clamp(-128, 127) * scale

        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"SmoothQuant W8A8 done -> {output_dir}")
        return output_dir

    def finalize(self, output_dir: str) -> None:
        pass


def _collect_activation_scales(model, tokenizer, calib_data) -> dict:
    import torch

    scales = {}
    hooks = []

    def _make_hook(name):
        def hook_fn(module, input, output):
            x = input[0] if isinstance(input, tuple) else input
            abs_max = x.abs().amax(dim=list(range(x.dim() - 1)))
            if name in scales:
                scales[name] = torch.max(scales[name], abs_max)
            else:
                scales[name] = abs_max
        return hook_fn

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            hooks.append(module.register_forward_hook(_make_hook(name)))

    model.eval()
    with torch.no_grad():
        for sample in calib_data[:32]:
            ids = sample["input_ids"].unsqueeze(0).to(next(model.parameters()).device)
            model(ids)

    for h in hooks:
        h.remove()
    return scales


def _load_calib_texts(calib_dir, tokenizer, max_samples=64) -> list:
    if not calib_dir:
        return []

    calib_path = Path(calib_dir)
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
                    if len(texts) >= max_samples:
                        break
        if len(texts) >= max_samples:
            break
    return [tokenizer(t, return_tensors="pt", truncation=True, max_length=2048) for t in texts]
