"""性能预测 — prefill / decode 吞吐 / 延迟估算.

参考 kvsim_cli/kvsim/compute.py 的完整稳态模型:
- Prefill: compute-bound, 考虑 MFU、PP bubble
- Decode: memory-bandwidth-bound, 考虑 HBM 容量 → batch size、
  compute/memory-bound 交叉点、带宽瓶颈识别

全新实现, 适配量化场景, 支持量化前后对比。

附加: ``predict_decode_with_kernel_lut`` 接受 ``KernelBenchLUT`` 实测
数据, 把"权重读取时间"这一项从解析公式替换为实测延迟之和, 形成
"算子融合 / 内核选择 → 计划器代价函数"的硬件感知闭环。
"""

from __future__ import annotations

import logging
from typing import Optional

from ..config.schema import ModelArchConfig, HardwareConfig
from ..core.types import QuantPlan, PerfEstimate
from .model_arch import (
    bits_to_bytes, compute_active_params,
    compute_flops_breakdown, compute_gflops_at_position,
)
from .memory_calc import (
    compute_weight_memory, compute_kv_memory,
    compute_h_kb_per_token, compute_activation_memory,
)

logger = logging.getLogger(__name__)


# ============================================================
# Prefill 性能预测
# ============================================================

def predict_prefill(
    arch: ModelArchConfig,
    hardware: HardwareConfig,
    plan: QuantPlan,
    mfu: float = 0.35,
) -> PerfEstimate:
    """Prefill 性能预测.

    Prefill 是 compute-bound:
    - G = linear_const + pos_coef × avg_position
    - tok/s = K × MFU / G
    - latency = seq_len / tok_s

    对量化的影响: 低比特权重不改变 FLOPs 总量
    (计算仍在 FP16/BF16 进行), 但可减少内存加载时间。
    在 compute-bound 场景下量化不改善 prefill。
    """
    seq_len = hardware.target_seq_len
    avg_position = seq_len / 2  # 平均位置

    # G: GFLOPs/token at avg position
    g_gflops = compute_gflops_at_position(arch, int(avg_position))

    # K: 总算力 (TFLOPS → PFLOPS)
    if hardware.compute_flops_tflops and hardware.compute_flops_tflops > 0:
        k_pflops = hardware.compute_flops_tflops / 1000
    else:
        k_pflops = 0.020  # 20 TFLOPS 保守默认

    # P: tokens/s = K(PFLOPS) × MFU × 1e6 / G(GFLOPs)
    effective_pflops = k_pflops * mfu
    tok_per_s = effective_pflops * 1e6 / g_gflops if g_gflops > 0 else 0

    # 带宽检查: prefill 也可能 memory-bound (低端设备)
    weight = compute_weight_memory(arch, plan)
    if hardware.memory_bandwidth_gbs and hardware.memory_bandwidth_gbs > 0:
        # 每 token 需读取 weight 一次 (simplification)
        bw_limited_tok_s = (hardware.memory_bandwidth_gbs * 1e9) / (weight["total_gb"] * 1e9 / seq_len) if weight["total_gb"] > 0 else float("inf")
        # 取两者中较小的 (瓶颈)
        if bw_limited_tok_s < tok_per_s:
            tok_per_s = bw_limited_tok_s

    latency_ms = (seq_len / tok_per_s * 1000) if tok_per_s > 0 else float("inf")

    return PerfEstimate(
        prefill_tok_per_s=tok_per_s,
        prefill_latency_ms=latency_ms,
    )


# ============================================================
# Decode 性能预测
# ============================================================

def predict_decode(
    arch: ModelArchConfig,
    hardware: HardwareConfig,
    plan: QuantPlan,
    mfu: float = 0.35,
) -> PerfEstimate:
    """Decode 性能预测.

    参考 kvsim compute_decode():
    1. 从 HBM 容量算最大 batch size:
       bs = (HBM_avail - weight) / kv_per_request
    2. Memory-bound: steps/s = bandwidth / (weight + kv_all_batch)
    3. Compute-bound: steps/s = compute / (2 × weight × bs)
    4. 实际 = min(memory_bound, compute_bound)
    5. tps = steps/s × bs
    """
    weight = compute_weight_memory(arch, plan)
    weight_gb = weight["total_gb"]

    # 平均 KV bits
    avg_kv_bits = 16
    if plan.layers:
        avg_kv_bits = int(sum(s.kv_bits for s in plan.layers) / len(plan.layers))

    seq_len = hardware.target_seq_len

    # 单请求 KV 内存
    per_req_kv_gb = compute_kv_memory(arch, avg_kv_bits, seq_len, 1)

    # 可用内存 = peak - weight - activation - overhead
    activation_gb = compute_activation_memory(arch, seq_len, 1)
    overhead_gb = 0.5
    avail_gb = hardware.peak_memory_gb - weight_gb - activation_gb - overhead_gb

    # 最大 batch size
    if per_req_kv_gb > 0 and avail_gb > 0:
        max_batch = max(1, int(avail_gb / per_req_kv_gb))
    else:
        max_batch = 1

    bs = min(max_batch, hardware.max_batch_size) if hardware.max_batch_size > 0 else max_batch

    # Decode 每步需读取: weight + batch 内所有 KV
    kv_all_batch_gb = per_req_kv_gb * bs
    read_per_step_gb = weight_gb + kv_all_batch_gb

    # --- Memory-bound (主要瓶颈) ---
    if hardware.memory_bandwidth_gbs and hardware.memory_bandwidth_gbs > 0:
        bw_gbs = hardware.memory_bandwidth_gbs
    else:
        bw_gbs = 200.0
    mem_steps_per_s = bw_gbs / read_per_step_gb if read_per_step_gb > 0 else 0

    # --- Compute-bound ---
    if hardware.compute_flops_tflops and hardware.compute_flops_tflops > 0:
        compute_flops_s = hardware.compute_flops_tflops * 1e12
    else:
        compute_flops_s = 20e12
    # decode 每步 FLOPs ≈ 2 × active_params × bs
    active_params = compute_active_params(arch)
    compute_steps_per_s = compute_flops_s / (2 * active_params * bs) if active_params > 0 and bs > 0 else float("inf")

    # 实际 steps/s = min(memory, compute)
    steps_per_s = min(mem_steps_per_s, compute_steps_per_s)
    bottleneck = "memory" if mem_steps_per_s <= compute_steps_per_s else "compute"

    # TPS / TPOT
    tps = steps_per_s * bs
    tpot_ms = (1000 / steps_per_s) if steps_per_s > 0 else float("inf")

    # Decode MFU
    actual_pflops = 2 * active_params * bs * steps_per_s / 1e15
    peak_pflops = (hardware.compute_flops_tflops or 20) / 1000
    decode_mfu = actual_pflops / peak_pflops if peak_pflops > 0 else 0

    return PerfEstimate(
        prefill_tok_per_s=0.0,
        prefill_latency_ms=0.0,
        decode_max_batch=max_batch,
        decode_tps=tps,
        decode_tpot_ms=tpot_ms,
    )


# ============================================================
# 量化前后对比
# ============================================================

def predict_quantization_gain(
    arch: ModelArchConfig,
    hardware: HardwareConfig,
    plan: QuantPlan,
) -> dict:
    """对比 FP16 baseline 和量化方案的性能差异.

    返回: {fp16: PerfEstimate, quantized: PerfEstimate, gain: dict}
    """
    from ..core.types import QuantPlan as QP, LayerQuantSpec as LS

    # FP16 baseline
    fp16_plan = QP(layers=[LS(i, 16, 16) for i in range(arch.num_layers)])
    fp16_prefill = predict_prefill(arch, hardware, fp16_plan)
    fp16_decode = predict_decode(arch, hardware, fp16_plan)

    # Quantized
    q_prefill = predict_prefill(arch, hardware, plan)
    q_decode = predict_decode(arch, hardware, plan)

    return {
        "fp16_prefill": fp16_prefill,
        "fp16_decode": fp16_decode,
        "quant_prefill": q_prefill,
        "quant_decode": q_decode,
        "gain": {
            "prefill_speedup": q_prefill.prefill_tok_per_s / fp16_prefill.prefill_tok_per_s if fp16_prefill.prefill_tok_per_s > 0 else 0,
            "decode_tps_speedup": q_decode.decode_tps / fp16_decode.decode_tps if fp16_decode.decode_tps > 0 else 0,
            "batch_size_gain": q_decode.decode_max_batch / fp16_decode.decode_max_batch if fp16_decode.decode_max_batch > 0 else 0,
            "tpot_improvement": fp16_decode.decode_tpot_ms / q_decode.decode_tpot_ms if q_decode.decode_tpot_ms > 0 else 0,
        },
    }


# ============================================================
# Kernel-LUT 感知的 decode 预测 (硬件感知闭环)
# ============================================================

def predict_decode_with_kernel_lut(
    arch: ModelArchConfig,
    hardware: HardwareConfig,
    plan: QuantPlan,
    lut,                     # KernelBenchLUT (避免循环 import, 用鸭子类型)
    backend: Optional[str] = None,
) -> PerfEstimate:
    """用实测内核延迟修正 decode 预测.

    对每层 Linear 查 LUT 拿到该 (M, N, K, bits, group, backend) 的实测延迟,
    把"内存搬运/计算"那一项替换成实测之和。LUT 缺项时退回到解析公式
    (``predict_decode``)。

    这个函数让 Planner 能够基于"该层真实跑出来多快"做决策, 而不是
    只看带宽和 FLOPs 的理论上限。
    """
    # 没有 LUT 时直接退回解析估算
    if lut is None or not getattr(lut, "entries", None):
        return predict_decode(arch, hardware, plan)

    M = 1                                            # decode 默认 batch=1
    hidden = arch.hidden_size
    n_kv = arch.num_kv_heads * arch.head_dim
    ffn = arch.intermediate_size

    # 每层 Linear 形状 (output_dim, input_dim) — 与 HF Llama 风格一致
    shapes = {
        "q_proj":   (hidden, hidden),
        "k_proj":   (n_kv,   hidden),
        "v_proj":   (n_kv,   hidden),
        "o_proj":   (hidden, hidden),
        "gate_proj":(ffn,    hidden),
        "up_proj":  (ffn,    hidden),
        "down_proj":(hidden, ffn),
    }

    total_ms = 0.0
    hits = 0
    misses = 0
    for spec in plan.layers:
        for comp, (N, K) in shapes.items():
            bits = spec.get_component_bits(comp.replace("_proj", "_proj"))
            be = backend or _pick_lut_backend(lut, M, N, K, bits, spec.group_size)
            if be is None:
                misses += 1
                continue
            e = lut.lookup(
                backend=be, M=M, N=N, K=K, bits=bits, group_size=spec.group_size,
            )
            if e is None:
                misses += 1
                continue
            total_ms += e.latency_ms
            hits += 1

    if hits == 0:
        logger.info("LUT had no matching entries; falling back to analytic predict_decode.")
        return predict_decode(arch, hardware, plan)

    tpot_ms = total_ms       # 单 token 全部 Linear 耗时之和 ≈ 单步延迟
    tps = (1000.0 / tpot_ms) if tpot_ms > 0 else 0.0

    logger.info(
        f"LUT-aware decode: hits={hits} misses={misses} tpot={tpot_ms:.2f}ms tps={tps:.1f}"
    )

    base = predict_decode(arch, hardware, plan)
    return PerfEstimate(
        prefill_tok_per_s=base.prefill_tok_per_s,
        prefill_latency_ms=base.prefill_latency_ms,
        decode_max_batch=base.decode_max_batch,
        decode_tps=tps,
        decode_tpot_ms=tpot_ms,
    )


def _pick_lut_backend(lut, M, N, K, bits, group_size) -> Optional[str]:
    """从 LUT 里找一个能匹配 (M, N, K, bits, group) 的 backend 名."""
    for e in lut.entries.values():
        if (e.M, e.N, e.K, e.bits, e.group_size) == (M, N, K, bits, group_size):
            return e.backend
    return None
