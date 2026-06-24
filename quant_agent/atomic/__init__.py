"""Atomic — 原子级量化操作库.

提供细粒度的、可组合的量化操作。

核心组件:
    - QuantOps: Token/Channel/Neuron 级量化算子
    - PolicyEngine: 策略编排器，根据诊断组合操作
    - OutlierHandler: 异常值检测和处理
    - ChannelOps: 通道级专用操作
    - QuantPrimitives: 基础量化工具的原子级应用（outliers、scaling、smooth quant、AWQ等）

使用示例:
    >>> from quant_agent.atomic import QuantOps, PolicyEngine, AtomicDiagnostics
    >>>
    >>> # 创建诊断
    >>> diagnostics = AtomicDiagnostics(
    ...     neuron_importance=[[...], [...]],  # 每层的神经元重要性
    ...     layer_sensitivity=[0.8, 0.5, ...],
    ... )
    >>>
    >>> # 编排策略
    >>> engine = PolicyEngine()
    >>> plan = engine.compose_plan(diagnostics, num_layers=32, hidden_size=4096)
    >>>
    >>> # 应用原子操作
    >>> result = QuantOps.quantize_neurons(weights, neuron_importance)
"""

from .quant_ops import QuantOps, QuantResult
from .policy_engine import (
    PolicyEngine,
    AtomicDiagnostics,
    QuantPolicy,
    create_default_policy,
    create_aggressive_policy,
    create_conservative_policy,
)
from .outlier_handler import (
    OutlierDetector,
    OutlierHandler,
    OutlierGroup,
)
from .channel_ops import (
    ChannelMetrics,
    compute_channel_snr,
    compute_channel_importance,
    quantize_by_channel,
    analyze_attention_heads,
)

# 基础量化工具的原子级应用
from .quant_primitives import (
    OutlierInfo,
    ScalingInfo,
    AtomicQuantSpec,
    QuantMethod,
    OutlierDetector as PrimitiveOutlierDetector,
    PerChannelScaling,
    SmoothQuantTransformer,
    ActivationAwareQuantizer,
    GPTQHessianGuide,
    AtomicQuantizationEngine,
    create_quantization_plan,
)

__all__ = [
    # QuantOps
    "QuantOps",
    "QuantResult",
    # PolicyEngine
    "PolicyEngine",
    "AtomicDiagnostics",
    "QuantPolicy",
    "create_default_policy",
    "create_aggressive_policy",
    "create_conservative_policy",
    # OutlierHandler
    "OutlierDetector",
    "OutlierHandler",
    "OutlierGroup",
    # ChannelOps
    "ChannelMetrics",
    "compute_channel_snr",
    "compute_channel_importance",
    "quantize_by_channel",
    "analyze_attention_heads",
    # QuantPrimitives
    "OutlierInfo",
    "ScalingInfo",
    "AtomicQuantSpec",
    "QuantMethod",
    "PrimitiveOutlierDetector",
    "PerChannelScaling",
    "SmoothQuantTransformer",
    "ActivationAwareQuantizer",
    "GPTQHessianGuide",
    "AtomicQuantizationEngine",
    "create_quantization_plan",
]
