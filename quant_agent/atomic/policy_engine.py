"""PolicyEngine — 策略编排器.

根据原子级诊断结果，组合原子量化操作，生成精细化的量化计划。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.types import QuantPlan, LayerQuantSpec

logger = logging.getLogger(__name__)


@dataclass
class AtomicDiagnostics:
    """原子级诊断结果.

    包含：
    - neuron_importance: [num_layers, hidden_size] 神经元重要性
    - channel_snr: [num_layers, num_heads] 通道信噪比
    - token_error: {token_id: error_score} token 错误分数
    - layer_sensitivity: [num_layers] 层级敏感度
    """
    neuron_importance: Optional[list[list[float]]] = None
    channel_snr: Optional[list[list[float]]] = None
    token_error: dict[int, float] = field(default_factory=dict)
    layer_sensitivity: list[float] = field(default_factory=list)

    def get_neuron_importance(self, layer_idx: int) -> list[float]:
        """获取某层的神经元重要性."""
        if self.neuron_importance and 0 <= layer_idx < len(self.neuron_importance):
            return self.neuron_importance[layer_idx]
        return []

    def get_channel_snr(self, layer_idx: int) -> list[float]:
        """获取某层的通道信噪比."""
        if self.channel_snr and 0 <= layer_idx < len(self.channel_snr):
            return self.channel_snr[layer_idx]
        return []

    def get_important_tokens(self, threshold: float = 0.8) -> set[int]:
        """获取重要 token 集合."""
        return {tid for tid, err in self.token_error.items() if err > threshold}


@dataclass
class QuantPolicy:
    """量化策略：定义如何在不同粒度上应用量化."""
    use_neuron_level: bool = False
    use_channel_level: bool = False
    use_token_level: bool = False
    use_dynamic_grouping: bool = True

    # 精度配置
    standard_bits: int = 4
    high_bits: int = 8
    importance_threshold: float = 0.7

    # 内存预算
    peak_memory_gb: float = 16.0


class PolicyEngine:
    """策略编排器.

    根据诊断结果，决定使用哪些原子操作，组合成量化计划。

    工作流程：
    1. 接收 AtomicDiagnostics
    2. 分析哪些层/通道/神经元需要高精度
    3. 选择合适的原子操作组合
    4. 生成 QuantPlan
    """

    def __init__(self, policy: Optional[QuantPolicy] = None):
        self.policy = policy or QuantPolicy()

    def compose_plan(
        self,
        diagnostics: AtomicDiagnostics,
        num_layers: int,
        hidden_size: int,
        num_heads: int = 32,
    ) -> QuantPlan:
        """根据诊断结果组合量化计划.

        Args:
            diagnostics: 原子级诊断结果
            num_layers: 模型层数
            hidden_size: 隐藏层维度
            num_heads: 注意力头数

        Returns:
            QuantPlan with fine-grained quantization specs
        """
        from ..core.types import QuantPlan, LayerQuantSpec

        layer_specs = []

        for layer_idx in range(num_layers):
            # 获取该层的诊断信息
            neuron_imp = diagnostics.get_neuron_importance(layer_idx)
            channel_snr = diagnostics.get_channel_snr(layer_idx)
            layer_sens = diagnostics.layer_sensitivity[layer_idx] if layer_idx < len(diagnostics.layer_sensitivity) else 0.5

            # 基于敏感度决定基础精度
            base_bits = self._determine_base_bits(layer_sens)

            # 创建层量化规格
            spec = LayerQuantSpec(
                layer_idx=layer_idx,
                weight_bits=base_bits,
                group_size=128,  # 默认 group_size
            )

            # 添加神经元级信息（如果启用）
            if self.policy.use_neuron_level and neuron_imp:
                spec.neuron_importance = neuron_imp
                spec.neuron_high_bits = self.policy.high_bits

            # 添加通道级信息（如果启用）
            if self.policy.use_channel_level and channel_snr:
                spec.channel_snr = channel_snr
                spec.channel_high_bits = self.policy.high_bits

            layer_specs.append(spec)

        # 创建量化计划
        plan = QuantPlan(
            plan_id=f"atomic_policy_{num_layers}layers",
            layers=layer_specs,
        )

        logger.info(f"Composed plan with {len(layer_specs)} layers, base_bits={base_bits}")
        return plan

    def _determine_base_bits(self, sensitivity: float) -> int:
        """根据敏感度决定基础精度."""
        if sensitivity > 0.8:
            return self.policy.high_bits
        elif sensitivity > 0.5:
            return max(self.policy.standard_bits, 6)  # 中等敏感度用 6-bit
        else:
            return self.policy.standard_bits

    def estimate_memory(self, plan, arch_config) -> dict:
        """估算量化计划的内存占用."""
        # 简化估算：基于平均位数
        from ..profiler.memory_calc import compute_total_memory

        # 这里可以调用现有的内存计算
        # 暂时返回占位符
        return {
            "estimated_weight_gb": 0.0,
            "estimated_kv_gb": 0.0,
            "estimated_total_gb": 0.0,
            "within_budget": True,
        }

    def refine_with_budget(
        self,
        diagnostics: AtomicDiagnostics,
        num_layers: int,
        hidden_size: int,
        num_heads: int,
        target_memory_gb: float,
    ) -> QuantPlan:
        """在内存预算约束下优化量化计划.

        如果初始计划超出预算，逐步放宽约束：
        1. 降低高精度区域的比例
        2. 减少高精度位数
        3. 最后降低基础精度
        """
        plan = self.compose_plan(diagnostics, num_layers, hidden_size, num_heads)
        memory_est = self.estimate_memory(plan, None)

        if memory_est["within_budget"]:
            return plan

        # 超出预算，需要优化
        logger.warning(f"Initial plan exceeds budget {target_memory_gb}GB, refining...")

        # 策略1：降低高位数
        if self.policy.high_bits > 6:
            self.policy.high_bits = 6
            plan = self.compose_plan(diagnostics, num_layers, hidden_size, num_heads)
            memory_est = self.estimate_memory(plan, None)
            if memory_est["within_budget"]:
                return plan

        # 策略2：提高重要性阈值（减少高精度区域）
        if self.policy.importance_threshold < 0.85:
            self.policy.importance_threshold = 0.85
            plan = self.compose_plan(diagnostics, num_layers, hidden_size, num_heads)
            memory_est = self.estimate_memory(plan, None)
            if memory_est["within_budget"]:
                return plan

        # 策略3：降低基础精度
        if self.policy.standard_bits > 3:
            self.policy.standard_bits = 3
            plan = self.compose_plan(diagnostics, num_layers, hidden_size, num_heads)

        logger.info(f"Refined plan with standard_bits={self.policy.standard_bits}, high_bits={self.policy.high_bits}")
        return plan


def create_default_policy() -> QuantPolicy:
    """创建默认策略."""
    return QuantPolicy(
        use_neuron_level=True,
        use_channel_level=True,
        use_token_level=False,  # token 级计算开销大
        use_dynamic_grouping=True,
        standard_bits=4,
        high_bits=8,
        importance_threshold=0.7,
    )


def create_aggressive_policy() -> QuantPolicy:
    """创建激进策略（更压缩）."""
    return QuantPolicy(
        use_neuron_level=True,
        use_channel_level=True,
        use_token_level=False,
        use_dynamic_grouping=True,
        standard_bits=3,
        high_bits=6,
        importance_threshold=0.8,
    )


def create_conservative_policy() -> QuantPolicy:
    """创建保守策略（更保真）."""
    return QuantPolicy(
        use_neuron_level=True,
        use_channel_level=True,
        use_token_level=False,
        use_dynamic_grouping=False,
        standard_bits=6,
        high_bits=12,
        importance_threshold=0.6,
    )
