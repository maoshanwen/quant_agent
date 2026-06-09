"""BnB NF4 Modifier — bitsandbytes NormalFloat4.

信息论最优的 4-bit 数据类型, 专为正态分布权重设计, QLoRA 标配。
包: bitsandbytes (pip install bitsandbytes)
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from ..modifier_base import QuantModifier

if TYPE_CHECKING:
    from ...core.types import ModifierConfig, LayerQuantSpec

logger = logging.getLogger(__name__)


def _detect_existing_quant(model_path: str) -> dict | None:
    """\u8bfb config.json 看是否已带 quantization_config (e.g. QLoRA merged model)."""
    cfg = Path(model_path) / "config.json"
    if not cfg.is_file():
        return None
    try:
        with cfg.open() as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data.get("quantization_config")


def _passthrough_copy(src: str, dst: str) -> str:
    """\u8f7b\u91cf\u62f7\u8d1d\u5df2\u91cf\u5316\u6a21\u578b\u5230 output_dir (\u4f18\u5148 symlink)."""
    src_p, dst_p = Path(src), Path(dst)
    if dst_p.exists():
        shutil.rmtree(dst_p)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src_p.resolve(), dst_p, target_is_directory=True)
        logger.info(f"Passthrough symlinked {src} -> {dst}")
    except OSError:
        shutil.copytree(src_p, dst_p)
        logger.info(f"Passthrough copied {src} -> {dst} (symlink unavailable)")
    return str(dst_p)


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
        # \u9632\u6b62\u5bf9\u5df2\u91cf\u5316\u6a21\u578b (\u5982 QLoRA merged) \u91cd\u590d\u8df1\u8e0f BnB \u5bfc\u81f4
        # \u53cc\u91cd 4bit \u8fd1\u4f3c, \u8f93\u51fa\u9000\u5316\u4e3a\u4e71\u7801\u7684 bug
        existing = _detect_existing_quant(model_path)
        if existing:
            method = existing.get("quant_method", "?")
            qtype = (
                existing.get("bnb_4bit_quant_type")
                or existing.get("quant_method", "?")
            )
            logger.warning(
                f"Source already quantized (method={method}, type={qtype}); "
                f"skipping redundant BnB NF4 — passing through to {output_dir}"
            )
            return _passthrough_copy(model_path, output_dir)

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
