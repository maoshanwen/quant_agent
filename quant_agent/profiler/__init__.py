from .memory_calc import compute_weight_memory, compute_kv_memory, compute_total_memory
from .perf_predict import predict_prefill, predict_decode
from .sensitivity import compute_sensitivity_score

# 生命追踪 + 跳变检测 (Architecture A)
from .lifecycle_tracer import LifecycleTracer, LifecycleTrace, LayerSnapshot
from .jump_detector import JumpDetector, JumpEvent, NeuronJump, JumpType

# 稀疏 Hessian (来自 Architecture B — 测试驱动选样本)
from .sparse_hessian import (
    TestDrivenSelector,
    SparseHessianComputer,
    TaskAwareQuantizationEngine,
    compare_with_full_calibration,
    create_output_evaluator,
)

# Token 级误差分析 (来自 Architecture B — 独特粒度)
from .token_error import TokenErrorAnalyzer

__all__ = [
    "compute_weight_memory", "compute_kv_memory", "compute_total_memory",
    "predict_prefill", "predict_decode", "compute_sensitivity_score",
    # 生命追踪 + 跳变检测
    "LifecycleTracer", "LifecycleTrace", "LayerSnapshot",
    "JumpDetector", "JumpEvent", "NeuronJump", "JumpType",
    # 稀疏 Hessian
    "TestDrivenSelector",
    "SparseHessianComputer",
    "TaskAwareQuantizationEngine",
    "compare_with_full_calibration",
    "create_output_evaluator",
    # Token 误差
    "TokenErrorAnalyzer",
]
