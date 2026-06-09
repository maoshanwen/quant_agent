"""KernelBackend — 算子融合 / 推理内核选择层.

该子包把社区里成熟的 weight-only 量化推理内核 (AutoAWQ GEMM/GEMV、
Marlin、ExLlamaV2、llama.cpp Q4_K、TensorRT-LLM W4A8 等) 抽象成可
查询的"内核描述符" (KernelDescriptor), 并提供:

- ``KernelBackendRegistry``: 自动注册 / 查询所有已知后端
- ``select_kernel(...)``: 基于 (shape, bits, group, hardware, batch)
  选出最合适的后端, 给 Planner / Modifier 当作硬件感知决策依据

设计灵感:
- Marlin (IST-DASLab): https://github.com/IST-DASLab/marlin
- AutoAWQ:             https://github.com/casper-hansen/AutoAWQ
- ExLlamaV2:           https://github.com/turboderp-org/exllamav2
- llama.cpp Q4_K:      https://github.com/ggml-org/llama.cpp
- TensorRT-LLM W4A8:   https://github.com/NVIDIA/TensorRT-LLM
"""

from .registry import KernelBackendRegistry, KernelDescriptor, FusionFeatures
from .selector import select_kernel, KernelSelection

__all__ = [
    "KernelBackendRegistry",
    "KernelDescriptor",
    "FusionFeatures",
    "select_kernel",
    "KernelSelection",
]
