"""Tracer — 链式追踪系统.

追踪单样本在量化全流程中的变化，定位劣化点。

核心组件:
    - SampleId: 样本唯一标识
    - TraceRecorder: 记录各阶段状态
    - TraceStore: 持久化存储
    - TracingHooks: 模型 Hook 集成
    - DegradationPoint: 劣化点记录

使用示例:
    >>> from quant_agent.tracer import SampleId, TraceRecorder, TraceStore, TracingHooks
    >>>
    >>> # 创建记录器
    >>> recorder = TraceRecorder()
    >>>
    >>> # 标记样本
    >>> sid = SampleId.create("user_123", "打开空调到26度")
    >>>
    >>> # 使用 Hook 自动追踪
    >>> hooks = TracingHooks(recorder)
    >>> hooks.set_current_sample(sid)
    >>> hooks.register_layer_hooks(model, num_layers=32)
    >>> output = model(input)  # 自动记录
    >>> hooks.remove_hooks()
    >>>
    >>> # 查看结果
    >>> trace = recorder.get_trace(sid)
    >>> print(trace.degradations)  # 劣化点列表
"""

from .sample_id import SampleId, SampleTrace, TracePoint, DegradationPoint
from .trace_recorder import TraceRecorder, _cosine_sim
from .trace_store import TraceStore
from .model_hooks import TracingHooks, AtomicQuantizationHooks, create_tracing_context

__all__ = [
    "SampleId",
    "SampleTrace",
    "TracePoint",
    "DegradationPoint",
    "TraceRecorder",
    "TraceStore",
    "TracingHooks",
    "AtomicQuantizationHooks",
    "create_tracing_context",
]
