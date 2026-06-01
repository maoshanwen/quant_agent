"""性能预测 — prefill / decode 吞吐 / 延迟估算.

参考 kvsim_cli/kvsim/compute.py 的完整稳态模型:
- Prefill: compute-bound, 考虑 MFU、PP bubble
- Decode: memory-bandwidth-bound, 考虑 HBM 容量 → batch size、
  compute/memory-bound 交叉点、带宽瓶颈识别

全新实现, 适配量化场景, 支持量化前后对比。
"""

from __future__ import annotations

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
