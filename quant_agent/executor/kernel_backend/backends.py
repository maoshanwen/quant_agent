"""内置的 weight-only 推理内核描述符.

这里把社区主流 W4/W8 weight-only 内核的关键参数固化下来, 用于
Planner / Selector 做硬件感知决策。新的内核可以通过 ``KernelBackendRegistry.register``
追加, 不必修改本文件。

数据来源 (公开仓库 README / 论文):

- Marlin                 https://github.com/IST-DASLab/marlin
- AutoAWQ (GEMM / GEMV)  https://github.com/casper-hansen/AutoAWQ
- ExLlamaV2 (EXL2)       https://github.com/turboderp-org/exllamav2
- llama.cpp Q4_K_M       https://github.com/ggml-org/llama.cpp
- TensorRT-LLM W4A8      https://github.com/NVIDIA/TensorRT-LLM
- MLX-LM AWQ             https://github.com/ml-explore/mlx-lm
"""

from __future__ import annotations

from .registry import FusionFeatures, KernelBackendRegistry, KernelDescriptor


# ============================================================
# NVIDIA CUDA — W4A16 weight-only
# ============================================================

_MARLIN = KernelDescriptor(
    name="marlin",
    source_url="https://github.com/IST-DASLab/marlin",
    weight_bits=(4,),
    activation_bits=(16,),
    group_sizes=(-1, 128),
    platforms=("nvidia_cuda",),
    min_compute_capability=8.0,   # Ampere / Ada (Orin Ampere SM87 OK)
    batch_sweet_spot=(1, 32),     # Marlin 在 1~32 都接近 4x 理想
    max_batch=64,
    symmetric_only=True,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=True,
        weight_repacked=True,
        fp16_weight_cache=False,
        fused_epilogue=False,
    ),
    python_package="marlin",
    notes=(
        "FP16xINT4 GEMM kernel, near-ideal 4x speedup up to batch 16-32. "
        "Offline weight + scale repack into TC-friendly tile layout."
    ),
)

_AUTOAWQ_GEMM = KernelDescriptor(
    name="autoawq_gemm",
    source_url="https://github.com/casper-hansen/AutoAWQ",
    weight_bits=(4,),
    activation_bits=(16,),
    group_sizes=(64, 128),
    platforms=("nvidia_cuda",),
    min_compute_capability=7.5,   # Turing+
    batch_sweet_spot=(1, 8),
    max_batch=-1,
    symmetric_only=False,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=False,
        weight_repacked=True,
        fp16_weight_cache=False,
        fused_epilogue=False,
    ),
    python_package="awq",
    notes=(
        "AutoAWQ WQLinear_GEMM. Much faster than FP16 at batch < 8, "
        "good for prefill / large context."
    ),
)

_AUTOAWQ_GEMV = KernelDescriptor(
    name="autoawq_gemv",
    source_url="https://github.com/casper-hansen/AutoAWQ",
    weight_bits=(4,),
    activation_bits=(16,),
    group_sizes=(64, 128),
    platforms=("nvidia_cuda",),
    min_compute_capability=7.5,
    batch_sweet_spot=(1, 1),       # 仅 batch=1 decode
    max_batch=1,
    symmetric_only=False,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=False,
        weight_repacked=True,
        fp16_weight_cache=False,
        fused_epilogue=False,
    ),
    python_package="awq",
    notes="AutoAWQ WQLinear_GEMV: ~20% faster than GEMM at batch=1.",
)

# 师妹的 OAWQLinear (M=1 GEMV + M>1 dequant+cuBLAS HGEMM) 设计;
# 在 Orin 上对 AutoAWQ 默认实现的进一步优化.
_OAWQ_LINEAR = KernelDescriptor(
    name="oawq_linear",
    source_url="internal/oawq_linear",   # 师妹工作, 暂未开源
    weight_bits=(4,),
    activation_bits=(16,),
    group_sizes=(128,),
    platforms=("nvidia_cuda",),
    min_compute_capability=8.0,
    batch_sweet_spot=(1, 16),
    max_batch=-1,
    symmetric_only=False,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=True,
        weight_repacked=True,
        fp16_weight_cache=True,       # M>2 路径缓存 FP16 权重复用
        fused_epilogue=False,
    ),
    python_package="oawq_linear",   # 师妹的 kernel; 装好 import 名后自动启用
    notes=(
        "OAWQLinear: M=1 双 GEMV 路径 (基础/宽输出) + M>1 反量化缓存 "
        "+ cuBLAS HGEMM 复用, 针对 Orin memory-bound 场景优化."
    ),
)

_EXLLAMAV2_EXL2 = KernelDescriptor(
    name="exllamav2_exl2",
    source_url="https://github.com/turboderp-org/exllamav2",
    weight_bits=(2, 3, 4, 5, 6, 8),
    activation_bits=(16,),
    group_sizes=(32, 64, 128),
    platforms=("nvidia_cuda",),
    min_compute_capability=7.5,
    batch_sweet_spot=(1, 4),
    max_batch=-1,
    symmetric_only=False,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=False,
        weight_repacked=True,
        fp16_weight_cache=False,
        supports_act_order=True,
        fused_epilogue=False,
    ),
    python_package="exllamav2",
    notes=(
        "EXL2 / GPTQ 内核, 支持 2-8 bit 混合比特率, 单层内可分段不同精度."
    ),
)

_TRTLLM_W4A8 = KernelDescriptor(
    name="trtllm_w4a8_awq",
    source_url="https://github.com/NVIDIA/TensorRT-LLM",
    weight_bits=(4,),
    activation_bits=(8,),
    group_sizes=(128,),
    platforms=("nvidia_cuda",),
    min_compute_capability=8.9,   # 主要在 Hopper / Ada
    batch_sweet_spot=(1, 64),
    max_batch=-1,
    symmetric_only=False,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=True,
        weight_repacked=True,
        fp16_weight_cache=False,
        fused_epilogue=True,
    ),
    python_package="tensorrt_llm",
    notes="TensorRT-LLM Int4-FP8 AWQ (W4A8), 大批量推理首选.",
)

_GPTQ_MARLIN_24 = KernelDescriptor(
    name="marlin_24_sparse",
    source_url="https://github.com/IST-DASLab/marlin",
    weight_bits=(4,),
    activation_bits=(16,),
    group_sizes=(-1, 128),
    platforms=("nvidia_cuda",),
    min_compute_capability=8.0,
    batch_sweet_spot=(1, 32),
    max_batch=64,
    symmetric_only=True,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=True,
        weight_repacked=True,
        sparse_2_4=True,
    ),
    python_package="marlin",
    notes="Marlin 2:4 sparse 变体, 在 Ampere TC 上再叠 2x 加速.",
)

# ============================================================
# llama.cpp / GGUF — CPU + Metal + CUDA 多后端
# ============================================================

_LLAMACPP_Q4_K_M = KernelDescriptor(
    name="llamacpp_q4_k_m",
    source_url="https://github.com/ggml-org/llama.cpp",
    weight_bits=(4,),
    activation_bits=(16,),
    group_sizes=(32,),            # K-quant 默认 32 元素超块
    platforms=("mac_metal", "nvidia_cuda"),
    min_compute_capability=0.0,
    batch_sweet_spot=(1, 8),
    max_batch=-1,
    symmetric_only=False,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=False,
        weight_repacked=True,
        fp16_weight_cache=False,
        fused_epilogue=False,
    ),
    python_package=None,
    notes="GGUF Q4_K_M: 跨平台部署首选, Apple Metal / CUDA / CPU 都有专用 kernel.",
)

# ============================================================
# Apple Metal — MLX 后端
# ============================================================

_MLX_AWQ = KernelDescriptor(
    name="mlx_awq",
    source_url="https://github.com/ml-explore/mlx-lm",
    weight_bits=(4,),
    activation_bits=(16,),
    group_sizes=(32, 64, 128),
    platforms=("mac_metal",),
    min_compute_capability=0.0,
    batch_sweet_spot=(1, 4),
    max_batch=-1,
    symmetric_only=False,
    features=FusionFeatures(
        fused_dequant_matmul=True,
        zero_point_prefused=False,
        weight_repacked=True,
        fp16_weight_cache=False,
        fused_epilogue=False,
    ),
    python_package="mlx_lm",
    notes="MLX-LM AWQ 后端, Apple Silicon 上的官方 AWQ 推理路径.",
)

# ============================================================
# 兜底: 纯 PyTorch / Triton 通用反量化路径
# ============================================================

_TORCH_TRITON = KernelDescriptor(
    name="torch_triton",
    source_url="https://github.com/openai/triton",
    weight_bits=(4, 8),
    activation_bits=(16,),
    group_sizes=(-1, 32, 64, 128),
    platforms=("nvidia_cuda", "mac_metal"),
    min_compute_capability=0.0,
    batch_sweet_spot=(1, 16),
    max_batch=-1,
    symmetric_only=False,
    features=FusionFeatures(
        fused_dequant_matmul=False,    # 通用路径默认不做 epilogue 融合
        zero_point_prefused=False,
        weight_repacked=False,
    ),
    python_package="triton",
    notes="兜底通用内核, 任何 (bits, group) 都能跑但速度最慢, 用于功能性 fallback.",
)


# ---- 一次性注册全部 ----
_ALL_BACKENDS = (
    _MARLIN,
    _AUTOAWQ_GEMM,
    _AUTOAWQ_GEMV,
    _OAWQ_LINEAR,
    _EXLLAMAV2_EXL2,
    _TRTLLM_W4A8,
    _GPTQ_MARLIN_24,
    _LLAMACPP_Q4_K_M,
    _MLX_AWQ,
    _TORCH_TRITON,
)

for _d in _ALL_BACKENDS:
    KernelBackendRegistry.register(_d)
