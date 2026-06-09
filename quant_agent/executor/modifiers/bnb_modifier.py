"""BnB NF4 Modifier — bitsandbytes NormalFloat4.

信息论最优的 4-bit 数据类型, 专为正态分布权重设计, QLoRA 标配。
包: bitsandbytes (pip install bitsandbytes)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..modifier_base import QuantModifier

if TYPE_CHECKING:
    from ...core.types import ModifierConfig, LayerQuantSpec

logger = logging.getLogger(__name__)


class BnBNF4Modifier(QuantModifier):
    name = "bnb_nf4"
    requires_calibration = False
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
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map={"": 0},
            trust_remote_code=True,
        )
        model.save_pretrained(output_dir)
        del model
        torch.cuda.empty_cache()
        tokenizer.save_pretrained(output_dir)
        logger.info(f"BnB NF4 done -> {output_dir}")
        return output_dir

    def finalize(self, output_dir: str) -> None:
        pass
