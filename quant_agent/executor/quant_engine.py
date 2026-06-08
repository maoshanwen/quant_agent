"""量化执行引擎 — 通过 ModifierRegistry 调度量化方法.

参考 llm-compressor 的 Recipe + Modifier 架构:
- 每种方法是独立的 QuantModifier 子类 (executor/modifiers/ 下)
- ModifierRegistry 自动发现并注册所有可用方法
- 支持 QuantRecipe 多步骤组合 (如 SmoothQuant + GPTQ)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from ..core.types import QuantPlan, QuantRecipe, ModifierConfig
from .modifier_registry import ModifierRegistry

logger = logging.getLogger(__name__)


class QuantEngine:
    """量化后端调度器 — 基于 ModifierRegistry."""

    def __init__(self) -> None:
        ModifierRegistry.discover()

    def quantize(
        self,
        model_path: str,
        plan: QuantPlan,
        calib_data_dir: str,
        use_sequential_pipeline: bool = False,
    ) -> str:
        """按 plan 中每层的 method 分发到对应的 Modifier."""
        methods = set(s.method for s in plan.layers if s.method != "skip")
        logger.info(f"Quantizing {model_path} with methods: {methods}")

        output_dir = str(
            Path(model_path).parent / f"{Path(model_path).name}_quant_{plan.plan_id}"
        )
        os.makedirs(output_dir, exist_ok=True)

        if use_sequential_pipeline:
            return self._quantize_sequential(model_path, plan, calib_data_dir, output_dir)

        for method in methods:
            layers = [s for s in plan.layers if s.method == method]
            try:
                modifier_cls = ModifierRegistry.get(method)
            except ValueError:
                logger.warning(f"Unknown method: {method}, skipping.")
                continue

            modifier = modifier_cls()
            config = ModifierConfig(
                bits=layers[0].weight_bits,
                group_size=layers[0].group_size,
            )
            modifier.initialize(model_path, config)
            modifier.quantize(model_path, layers, calib_data_dir, output_dir)
            modifier.finalize(output_dir)

        return output_dir

    def quantize_recipe(
        self,
        model_path: str,
        recipe: QuantRecipe,
        calib_data_dir: str,
    ) -> str:
        """按 QuantRecipe 的步骤顺序执行多步量化.

        每一步的输出是下一步的输入, 支持组合策略如:
        SmoothQuant 平滑 -> GPTQ 量化权重 -> KV cache INT4
        """
        current_model = model_path

        for step_idx, step in enumerate(recipe.steps):
            step_output = str(
                Path(current_model).parent
                / f"{Path(current_model).name}_step{step_idx}_{step.modifier_name}"
            )
            os.makedirs(step_output, exist_ok=True)

            try:
                modifier_cls = ModifierRegistry.get(step.modifier_name)
            except ValueError:
                logger.warning(f"Unknown modifier: {step.modifier_name}, skipping step {step_idx}")
                continue

            modifier = modifier_cls()
            modifier.initialize(current_model, step.config)

            from ..core.types import LayerQuantSpec
            if step.target_layers is not None:
                layer_specs = [
                    LayerQuantSpec(
                        layer_idx=i,
                        weight_bits=step.config.bits,
                        method=step.modifier_name,
                        group_size=step.config.group_size,
                    )
                    for i in step.target_layers
                ]
            else:
                layer_specs = [
                    LayerQuantSpec(
                        layer_idx=0,
                        weight_bits=step.config.bits,
                        method=step.modifier_name,
                        group_size=step.config.group_size,
                    )
                ]

            modifier.quantize(current_model, layer_specs, calib_data_dir, step_output)
            modifier.finalize(step_output)
            current_model = step_output

            logger.info(f"Recipe step {step_idx} ({step.modifier_name}) done -> {step_output}")

        return current_model

    def _quantize_sequential(
        self,
        model_path: str,
        plan: QuantPlan,
        calib_data_dir: str,
        output_dir: str,
    ) -> str:
        """使用 SequentialQuantPipeline 逐层量化 (低内存模式)."""
        from .pipeline import SequentialQuantPipeline

        pipeline = SequentialQuantPipeline()
        return pipeline(model_path, plan, calib_data_dir, output_dir)

    @staticmethod
    def available_methods() -> list[str]:
        return ModifierRegistry.available()
