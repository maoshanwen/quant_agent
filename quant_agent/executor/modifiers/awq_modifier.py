"""AWQ Modifier — 激活感知权重量化, 保护 salient weight channels.

特点: 比 GPTQ 快, 精度接近, 特别适合 4-bit。
包: autoawq (pip install autoawq)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..modifier_base import QuantModifier

if TYPE_CHECKING:
    from ...core.types import ModifierConfig, LayerQuantSpec

logger = logging.getLogger(__name__)


class AWQModifier(QuantModifier):
    name = "awq"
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
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer

        bits = layer_specs[0].weight_bits if layer_specs else 4
        config = self._config if hasattr(self, "_config") else None

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoAWQForCausalLM.from_pretrained(model_path, trust_remote_code=True)

        quant_config = {
            "zero_point": not (config.symmetric if config else True),
            "q_group_size": config.group_size if config else 128,
            "w_bit": bits,
            "version": "GEMM",
        }
        model.quantize(tokenizer, quant_config=quant_config)
        model.save_quantized(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"AWQ {bits}-bit done -> {output_dir}")
        return output_dir

    def finalize(self, output_dir: str) -> None:
        pass
