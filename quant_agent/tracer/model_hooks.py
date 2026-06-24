"""Model Hooks — 模型追踪钩子集成.

在模型前向传播中插入 hook，实时追踪样本在各阶段的变化。
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


class TracingHooks:
    """追踪 Hook 管理器.

    功能：
    1. 注册 forward hook 到模型的各个层
    2. 捕获 embedding/activation 数据
    3. 记录到 TraceRecorder
    """

    def __init__(self, recorder=None):
        """
        Args:
            recorder: TraceRecorder 实例
        """
        self._recorder = recorder
        self._hooks = []
        self._current_sample_id = None
        self._stage_mapping = {}  # layer_idx -> stage_name

    def set_recorder(self, recorder) -> None:
        """设置 TraceRecorder."""
        self._recorder = recorder

    def set_current_sample(self, sample_id) -> None:
        """设置当前追踪的样本."""
        self._current_sample_id = sample_id

    def register_embedding_hooks(self, model: Any, stage_name: str = "embedding") -> list:
        """注册 embedding 层的 hook.

        Args:
            model: 模型
            stage_name: 阶段名称

        Returns:
            hook handles 列表
        """
        hooks = []

        def make_embedding_hook(name):
            def hook_fn(module, input, output):
                if self._recorder is None or self._current_sample_id is None:
                    return

                out = output[0] if isinstance(output, tuple) else output

                # 提取 embedding
                if hasattr(out, "flatten"):
                    embedding = out.flatten().tolist()
                elif hasattr(out, "cpu"):
                    import torch
                    embedding = out.cpu().flatten().tolist()
                else:
                    embedding = None

                self._recorder.record_stage(
                    self._current_sample_id,
                    stage_name,
                    {"module_name": name, "shape": list(out.shape) if hasattr(out, "shape") else []},
                    embedding=embedding,
                )
            return hook_fn

        # 查找 embedding 层
        for name, module in model.named_modules():
            if "embed" in name.lower():
                handle = module.register_forward_hook(make_embedding_hook(name))
                hooks.append(handle)
                logger.debug(f"Registered embedding hook on {name}")

        self._hooks.extend(hooks)
        return hooks

    def register_layer_hooks(
        self,
        model: Any,
        layer_indices: Optional[list[int]] = None,
        num_layers: int = 32,
        interval: int = 4,
    ) -> list:
        """注册层级的 forward hooks.

        Args:
            model: 模型
            layer_indices: 要追踪的层索引列表（默认每 interval 层追踪一次）
            num_layers: 总层数
            interval: 追踪间隔（每隔几层追踪一次）

        Returns:
            hook handles 列表
        """
        if layer_indices is None:
            layer_indices = list(range(0, num_layers, interval))
            if num_layers - 1 not in layer_indices:
                layer_indices.append(num_layers - 1)

        hooks = []

        def make_layer_hook(layer_idx, name):
            def hook_fn(module, input, output):
                if self._recorder is None or self._current_sample_id is None:
                    return

                out = output[0] if isinstance(output, tuple) else output

                # 提取 activation
                activation = None
                if hasattr(out, "cpu"):
                    try:
                        import torch
                        activation = out.cpu().flatten().tolist()
                    except Exception:
                        pass

                self._recorder.record_stage(
                    self._current_sample_id,
                    f"layer_{layer_idx}",
                    {"module_name": name, "shape": list(out.shape) if hasattr(out, "shape") else []},
                    activation=activation,
                )
            return hook_fn

        # 查找目标层并注册 hook
        for name, module in model.named_modules():
            layer_idx = self._extract_layer_idx(name)
            if layer_idx in layer_indices:
                handle = module.register_forward_hook(make_layer_hook(layer_idx, name))
                hooks.append(handle)
                logger.debug(f"Registered layer hook on {name} (layer {layer_idx})")

        self._hooks.extend(hooks)
        return hooks

    def register_quantization_hooks(
        self,
        model_before: Any,
        model_after: Any,
        sample_id,
    ) -> None:
        """对比量化前后的模型.

        Args:
            model_before: 量化前的模型
            model_after: 量化后的模型
            sample_id: 样本 ID
        """
        if self._recorder is None:
            return

        # 记录量化前的状态
        self._current_sample_id = sample_id
        self._hooks.extend(self.register_layer_hooks(model_before, num_layers=32, interval=8))

        # 前向传播量化前模型
        self._forward_with_sample(model_before, sample_id)

        # 清理 hooks
        self.remove_hooks()

        # 记录量化后的状态
        self._hooks.extend(self.register_layer_hooks(model_after, num_layers=32, interval=8))

        # 前向传播量化后模型
        self._forward_with_sample(model_after, sample_id)

    def _forward_with_sample(self, model: Any, sample_id) -> Any:
        """用样本进行前向传播."""
        # 这里需要实际的样本输入
        # 简化实现：假设模型可以直接调用
        try:
            if hasattr(model, "__call__"):
                # 创建 dummy input
                # 实际应该从 sample_id 获取真实输入
                return model
        except Exception as e:
            logger.warning(f"Forward pass failed: {e}")
        return model

    def _extract_layer_idx(self, name: str) -> int:
        """从模块名称中提取层索引."""
        parts = name.split(".")
        for i, p in enumerate(parts):
            if p in ("layers", "layer"):
                if i + 1 < len(parts):
                    try:
                        return int(parts[i + 1])
                    except ValueError:
                        continue
        return -1

    def remove_hooks(self) -> None:
        """移除所有 hooks."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        logger.debug("All tracing hooks removed")

    def __del__(self):
        """析构时清理 hooks."""
        self.remove_hooks()


class AtomicQuantizationHooks:
    """原子级量化的 Hook 集成.

    在量化过程中应用原子级操作。
    """

    def __init__(self, policy_engine=None):
        """
        Args:
            policy_engine: PolicyEngine 实例
        """
        self._policy_engine = policy_engine
        self._atomic_ops = None

    def apply_atomic_quantization(
        self,
        layer_weight: Any,
        layer_idx: int,
        atomic_diagnostics,
    ) -> Any:
        """对单层应用原子级量化.

        Args:
            layer_weight: 层权重
            layer_idx: 层索引
            atomic_diagnostics: 原子级诊断结果

        Returns:
            量化后的权重
        """
        if self._atomic_ops is None:
            from ..atomic.ops import AtomicOps as QuantOps
            self._atomic_ops = QuantOps()

        # 获取该层的神经元重要性
        neuron_importance = atomic_diagnostics.get_neuron_importance(layer_idx)
        if not neuron_importance:
            # 没有原子级信息，使用默认量化
            return layer_weight

        # 应用神经元级量化
        try:
            result = self._atomic_ops.quantize_neurons(
                weights=layer_weight,
                neuron_sensitivity=neuron_importance,
                bits=4,
                high_bits=8,
                sensitivity_threshold=0.7,
            )
            return result.quantized_weights
        except Exception as e:
            logger.warning(f"Atomic quantization failed for layer {layer_idx}: {e}")
            return layer_weight

    def modify_quantization_plan(
        self,
        original_plan,
        atomic_diagnostics,
    ) -> Any:
        """根据原子级诊断修改量化计划.

        Args:
            original_plan: 原始量化计划
            atomic_diagnostics: 原子级诊断结果

        Returns:
            修改后的量化计划
        """
        if original_plan is None:
            return None

        # 为每层添加原子级信息
        for layer_spec in original_plan.layers:
            layer_idx = layer_spec.layer_idx

            # 添加神经元重要性
            neuron_imp = atomic_diagnostics.get_neuron_importance(layer_idx)
            if neuron_imp:
                layer_spec.neuron_importance = neuron_imp
                layer_spec.neuron_high_bits = 8

            # 添加通道 SNR
            channel_snr = atomic_diagnostics.get_channel_snr(layer_idx)
            if channel_snr:
                layer_spec.channel_snr = channel_snr
                layer_spec.channel_high_bits = 8

        return original_plan


def create_tracing_context(recorder, sample_id, model):
    """创建追踪上下文.

    使用方式:
        with create_tracing_context(recorder, sample_id, model) as hooks:
            output = model(input)
        # hooks 会自动记录各阶段状态
    """
    hooks = TracingHooks(recorder)
    hooks.set_current_sample(sample_id)

    # 注册 hooks
    hooks.register_embedding_hooks(model)
    hooks.register_layer_hooks(model, num_layers=32, interval=4)

    class TracingContext:
        def __init__(self, h):
            self._hooks = h

        def __enter__(self):
            return self._hooks

        def __exit__(self, exc_type, exc_val, exc_tb):
            self._hooks.remove_hooks()

    return TracingContext(hooks)
