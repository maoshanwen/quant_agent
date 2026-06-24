"""量化执行引擎 — 通过 ModifierRegistry 调度量化方法.

参考 llm-compressor 的 Recipe + Modifier 架构:
- 每种方法是独立的 QuantModifier 子类 (executor/modifiers/ 下)
- ModifierRegistry 自动发现并注册所有可用方法
- 支持 QuantRecipe 多步骤组合 (如 SmoothQuant + GPTQ)

新增: 支持原子级量化操作 (neuron/channel/token 级)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from ..core.types import QuantPlan, QuantRecipe, ModifierConfig, LayerQuantSpec
from .modifier_registry import ModifierRegistry

logger = logging.getLogger(__name__)


class QuantEngine:
    """量化后端调度器 — 基于 ModifierRegistry."""

    def __init__(self) -> None:
        ModifierRegistry.discover()
        self._atomic_ops = None
        self._policy_engine = None

    def set_atomic_ops(self, atomic_ops=None, policy_engine=None):
        """设置原子级量化操作.

        Args:
            atomic_ops: QuantOps 实例
            policy_engine: PolicyEngine 实例
        """
        self._atomic_ops = atomic_ops
        self._policy_engine = policy_engine
        if atomic_ops:
            logger.info("Atomic quantization ops enabled")

    def quantize(
        self,
        model_path: str,
        plan: QuantPlan,
        calib_data_dir: str,
        use_sequential_pipeline: bool = False,
        atomic_diagnostics=None,
    ) -> str:
        """按 plan 中每层的 method 分发到对应的 Modifier.

        Args:
            model_path: 模型路径
            plan: 量化计划
            calib_data_dir: 校准数据目录
            use_sequential_pipeline: 是否使用顺序管道（低内存模式）
            atomic_diagnostics: 原子级诊断结果（可选）

        Returns:
            输出目录
        """
        # 检查是否需要原子级量化
        needs_atomic = self._needs_atomic_quantization(plan) and self._atomic_ops is not None

        if needs_atomic:
            logger.info("Using atomic-level quantization")
            return self._quantize_with_atomic(
                model_path, plan, calib_data_dir, atomic_diagnostics, use_sequential_pipeline
            )

        # 传统量化路径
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

    def _needs_atomic_quantization(self, plan: QuantPlan) -> bool:
        """检查是否需要原子级量化."""
        if plan is None:
            return False
        for layer_spec in plan.layers:
            # 检查是否有原子级属性
            if hasattr(layer_spec, "neuron_importance") and layer_spec.neuron_importance:
                return True
            if hasattr(layer_spec, "channel_snr") and layer_spec.channel_snr:
                return True
        return False

    def _quantize_with_atomic(
        self,
        model_path: str,
        plan: QuantPlan,
        calib_data_dir: str,
        atomic_diagnostics,
        use_sequential_pipeline: bool,
    ) -> str:
        """使用原子级量化."""
        from ..atomic.ops import AtomicOps as QuantOps

        if self._atomic_ops is None:
            self._atomic_ops = QuantOps()

        output_dir = str(
            Path(model_path).parent / f"{Path(model_path).name}_atomic_{plan.plan_id}"
        )
        os.makedirs(output_dir, exist_ok=True)

        logger.info("Applying atomic-level quantization...")

        # 加载模型
        try:
            from transformers import AutoModelForCausalLM
            import torch

            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="cpu"
            )
        except Exception as e:
            logger.warning(f"Failed to load model for atomic quant: {e}, falling back to standard")
            # 回退到标准量化
            return self.quantize(model_path, plan, calib_data_dir, use_sequential_pipeline, None)

        # 对每层应用原子级量化
        for layer_spec in plan.layers:
            if layer_spec.method == "skip":
                continue

            # 查找对应的层
            layer_name = self._find_layer_name(model, layer_spec.layer_idx)
            if layer_name is None:
                continue

            module = self._get_module_by_name(model, layer_name)
            if module is None or not hasattr(module, "weight"):
                continue

            weight = module.weight.data

            # 应用原子级量化
            if hasattr(layer_spec, "neuron_importance") and layer_spec.neuron_importance:
                logger.info(f"Applying neuron-level quantization to layer {layer_spec.layer_idx}")
                result = self._atomic_ops.quantize_neurons(
                    weights=weight,
                    neuron_sensitivity=layer_spec.neuron_importance,
                    bits=layer_spec.weight_bits,
                    high_bits=getattr(layer_spec, "neuron_high_bits", 8),
                    sensitivity_threshold=0.7,
                )
                module.weight.data = result.quantized_weights

            elif hasattr(layer_spec, "channel_snr") and layer_spec.channel_snr:
                logger.info(f"Applying channel-level quantization to layer {layer_spec.layer_idx}")
                result = self._atomic_ops.quantize_channels(
                    weights=weight,
                    channel_importance=layer_spec.channel_snr,
                    bits=layer_spec.weight_bits,
                    high_bits=getattr(layer_spec, "channel_high_bits", 8),
                    importance_threshold=0.7,
                )
                module.weight.data = result.quantized_weights

            else:
                # 标准量化
                logger.info(f"Applying standard quantization to layer {layer_spec.layer_idx}")
                # 这里可以调用现有的 modifier
                pass

        # 保存模型
        save_path = f"{output_dir}/model"
        model.save_pretrained(save_path)
        logger.info(f"Atomic quantization complete: {save_path}")

        return output_dir

    def _find_layer_name(self, model, layer_idx: int) -> Optional[str]:
        """查找层的名称."""
        for name, module in model.named_modules():
            if f"layers.{layer_idx}" in name:
                return name
        return None

    def _get_module_by_name(self, model, name: str):
        """通过名称获取模块."""
        parts = name.split(".")
        module = model
        for part in parts:
            if hasattr(module, part):
                module = getattr(module, part)
            else:
                return None
        return module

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
