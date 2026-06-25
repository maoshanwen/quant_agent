"""Atomic — 原子级量化操作库.

核心组件 (Architecture A):
    - AtomicOps: 量化算子 (uniform, neuron_mixed, outlier_split)
    - AtomicPrimitives: 基础分析 (outlier 检测, 神经元重要性, selective smooth)
    - AtomicPolicyEngine: 策略引擎 (渐进压缩 + 神经元级修复)
    - AtomicQuantizer: 量化执行引擎 (5 阶段管线 + 生命追踪)

使用示例:
    >>> from quant_agent.atomic import AtomicPolicyEngine, AtomicQuantizer
    >>>
    >>> engine = AtomicPolicyEngine()
    >>> plan = engine.plan(model_path, sensitivity, hardware)
    >>> quantizer = AtomicQuantizer(config)
    >>> output_dir, trace = quantizer.quantize(model_path, plan, calib_dir)
"""

from .ops import AtomicOps, QuantizedWeight
from .primitives import AtomicPrimitives, OutlierMap, CompensationPlan
from .policy import (
    AtomicPolicyEngine,
    create_default_atomic_config,
    create_aggressive_atomic_config,
    create_conservative_atomic_config,
)
from .quantizer import AtomicQuantizer
from .packed_linear import (
    PackedLinearAdapter,
    PackedWeightChunk,
    save_packed_adapters,
    load_packed_adapters,
    is_packed_atomic_dir,
    read_packed_manifest,
)
from .kv_cache import KVLayerRuntimeConfig, QuantizedKVCache, attach_quantized_kv_cache

__all__ = [
    # Ops
    "AtomicOps",
    "QuantizedWeight",
    # Primitives
    "AtomicPrimitives",
    "OutlierMap",
    "CompensationPlan",
    # Policy
    "AtomicPolicyEngine",
    "create_default_atomic_config",
    "create_aggressive_atomic_config",
    "create_conservative_atomic_config",
    # Quantizer
    "AtomicQuantizer",
    "PackedLinearAdapter",
    "PackedWeightChunk",
    "save_packed_adapters",
    "load_packed_adapters",
    "is_packed_atomic_dir",
    "read_packed_manifest",
    "KVLayerRuntimeConfig",
    "QuantizedKVCache",
    "attach_quantized_kv_cache",
]
