"""RTN Modifier — Round-to-Nearest, 最简单的权重量化.

特点: 无需校准数据, 最快, 但精度最低。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..modifier_base import QuantModifier

if TYPE_CHECKING:
    from ...core.types import ModifierConfig, LayerQuantSpec

logger = logging.getLogger(__name__)


class RTNModifier(QuantModifier):
    name = "rtn"
    requires_calibration = False
    requires_gpu = False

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
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bits = layer_specs[0].weight_bits if layer_specs else 4
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        if bits == 4:
            bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4")
        elif bits == 8:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        else:
            bnb_config = None

        model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=bnb_config, trust_remote_code=True,
        )
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"RTN {bits}-bit done -> {output_dir}")
        return output_dir

    def finalize(self, output_dir: str) -> None:
        pass
