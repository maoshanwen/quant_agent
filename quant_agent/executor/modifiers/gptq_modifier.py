"""GPTQ Modifier — 基于 Hessian 逆的逐层权重量化.

特点: 精度最高, 但需要校准数据计算 Hessian, 量化较慢。
包: auto-gptq (pip install auto-gptq)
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


class GPTQModifier(QuantModifier):
    name = "gptq"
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
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        from transformers import AutoTokenizer

        bits = layer_specs[0].weight_bits if layer_specs else 4
        config = self._config if hasattr(self, "_config") else None

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        calib_data = _load_calib_texts(calib_data_dir, tokenizer, max_samples=128)
        if not calib_data:
            raise ValueError("GPTQ quantization requires calibration data, but calib_data_dir is empty or missing.")

        quantize_config = BaseQuantizeConfig(
            bits=bits,
            group_size=config.group_size if config else 128,
            desc_act=config.desc_act if config else True,
            damp_percent=config.damp_percent if config else 0.01,
        )

        model = AutoGPTQForCausalLM.from_pretrained(
            model_path, quantize_config, trust_remote_code=True,
        )
        model.quantize(calib_data)
        model.save_quantized(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"GPTQ {bits}-bit done -> {output_dir}")
        return output_dir

    def finalize(self, output_dir: str) -> None:
        pass


def _load_calib_texts(calib_dir, tokenizer, max_samples=128) -> list:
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
