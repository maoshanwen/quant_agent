"""内存计算 — 权重 / KV cache / activation / 总预算.

参考 kvsim_cli/kvsim/kv_calc.py compute_kv() 的多架构精确公式，
以及 compute.py compute_decode() 的 HBM 容量模型。
全部面向量化场景重写: 支持 per-layer 不同 bit width。
"""

from __future__ import annotations

from ..config.schema import ModelArchConfig, HardwareConfig
from ..core.types import QuantPlan, MemoryEstimate, LayerQuantSpec
from .model_arch import (
    bits_to_bytes, compute_layer_params, compute_embedding_params,
    compute_attention_params, compute_ffn_params,
)


# ============================================================
# KV Cache 内存 — 多架构精确公式
# ============================================================

def compute_kv_bytes_per_token(
    arch: ModelArchConfig,
    kv_bits: int = 16,
    layer_idx: int = 0,
) -> float:
    """单层单 token 的 KV cache 字节数.

    参考 kvsim compute_kv():
    - MLA+DSA: (kv_lora_rank × bytes_latent + qk_rope_dim × bytes_rope)
    - GQA/MHA: 2 × num_kv_heads × head_dim × bytes
    """
    bpw = bits_to_bytes(kv_bits)

    if arch.kv_lora_rank is not None:
        # MLA 架构: KV 压缩到 lora_rank + rope 维度
        # 参考 kvsim: latent = kv_lora_rank × prec_bytes(latent)
        #             rope = qk_rope_dim × prec_bytes(rope)
        latent_bytes = arch.kv_lora_rank * bpw
        rope_dim = arch.qk_rope_dim or 64
        # rope 通常保持较高精度, 量化时最低 8bit
        rope_bpw = bits_to_bytes(max(kv_bits, 8))
        rope_bytes = rope_dim * rope_bpw
        return latent_bytes + rope_bytes

    # 标准 GQA/MHA: K 和 V 各 num_kv_heads × head_dim
    return 2 * arch.num_kv_heads * arch.head_dim * bpw


def compute_kv_memory(
    arch: ModelArchConfig,
    kv_bits: int = 16,
    seq_len: int = 2048,
    batch_size: int = 1,
) -> float:
    """KV cache 总内存 (GB), 统一 bit width."""
    per_token = compute_kv_bytes_per_token(arch, kv_bits)
    total = batch_size * seq_len * per_token * arch.num_layers
    return total / 1e9


def compute_kv_memory_per_layer(
    arch: ModelArchConfig,
    layer_kv_bits: list[int],
    seq_len: int = 2048,
    batch_size: int = 1,
) -> list[float]:
    """per-layer KV cache 内存 (GB), 支持每层不同 KV bit width."""
    result = []
    for i, kv_bits in enumerate(layer_kv_bits):
        per_token = compute_kv_bytes_per_token(arch, kv_bits, i)
        layer_gb = batch_size * seq_len * per_token / 1e9
        result.append(layer_gb)
    return result


def compute_h_kb_per_token(arch: ModelArchConfig, kv_bits: int = 16) -> float:
    """H 指标: 每 token KV cache 大小 (KB), 全部层求和.

    对标 kvsim 的 H (KB/token), 量化后按 bit 缩放。
    """
    per_token_bytes = sum(
        compute_kv_bytes_per_token(arch, kv_bits, i)
        for i in range(arch.num_layers)
    )
    return per_token_bytes / 1024


# ============================================================
# 权重内存 — per-layer 精细计算
# ============================================================

def compute_weight_memory(
    arch: ModelArchConfig, plan: QuantPlan
) -> dict:
    """量化后权重内存, 按层、按组件拆分.

    Returns:
        {per_layer: list[float], per_layer_detail: list[dict],
         embed_gb: float, total_gb: float}
    """
    layer_bits: dict[int, int] = {}
    for spec in plan.layers:
        layer_bits[spec.layer_idx] = spec.weight_bits

    per_layer = []
    per_layer_detail = []
    for i in range(arch.num_layers):
        bits = layer_bits.get(i, 16)
        bpw = bits_to_bytes(bits)

        attn = compute_attention_params(arch)
        ffn = compute_ffn_params(arch, i)

        attn_gb = attn["total"] * bpw / 1e9
        ffn_gb = ffn["total"] * bpw / 1e9
        norm_gb = 2 * arch.hidden_size * 2 / 1e9  # norms 保持 FP16

        layer_total = attn_gb + ffn_gb + norm_gb
        per_layer.append(layer_total)
        per_layer_detail.append({
            "layer_idx": i,
            "bits": bits,
            "attn_gb": attn_gb,
            "ffn_gb": ffn_gb,
            "norm_gb": norm_gb,
            "total_gb": layer_total,
        })

    embed = compute_embedding_params(arch)
    embed_gb = embed["total"] * bits_to_bytes(16) / 1e9  # embedding 保持 FP16

    return {
        "per_layer": per_layer,
        "per_layer_detail": per_layer_detail,
        "embed_gb": embed_gb,
        "total_gb": sum(per_layer) + embed_gb,
    }


def compute_weight_memory_at_bits(arch: ModelArchConfig, bits: int) -> float:
    """全模型以统一 bits 量化时的权重体积 (GB)."""
    bpw = bits_to_bytes(bits)
    total_params = sum(
        compute_layer_params(arch, i)["total"] for i in range(arch.num_layers)
    )
    embed_params = compute_embedding_params(arch)["total"]
    return total_params * bpw / 1e9 + embed_params * bits_to_bytes(16) / 1e9


# ============================================================
# Activation 内存
# ============================================================

def compute_activation_memory(
    arch: ModelArchConfig,
    seq_len: int = 2048,
    batch_size: int = 1,
) -> float:
    """推理时峰值激活内存 (GB).

    推理时只保留当前层的中间激活:
    - hidden_states: bs × seq × hidden × 2 bytes
    - attention scores: bs × heads × seq × seq × 2 bytes (flash attention 时不需要)
    - MLP intermediate: bs × seq × intermediate × 2 bytes
    - residual: bs × seq × hidden × 2 bytes
    峰值 = max(attention, MLP) + hidden + residual
    """
    hidden_bytes = batch_size * seq_len * arch.hidden_size * 2
    residual_bytes = hidden_bytes

    # Flash attention: 不 materialize 完整 attention matrix
    # 非 flash: bs × heads × seq × seq × 2
    attn_no_flash = batch_size * arch.num_heads * seq_len * seq_len * 2
    attn_flash = batch_size * seq_len * arch.num_heads * arch.head_dim * 2

    mlp_inter = arch.intermediate_size
    if arch.num_experts and arch.experts_per_tok:
        mlp_inter = (arch.moe_intermediate_size or arch.intermediate_size) * arch.experts_per_tok
    mlp_bytes = batch_size * seq_len * mlp_inter * 2

    # 假设使用 flash attention
    peak = max(attn_flash, mlp_bytes) + hidden_bytes + residual_bytes
    return peak / 1e9


# ============================================================
# 总内存预算
# ============================================================

def compute_total_memory(
    arch: ModelArchConfig,
    plan: QuantPlan,
    hardware: HardwareConfig,
) -> MemoryEstimate:
    """总内存 = 权重 + KV cache + 激活 + 系统开销."""
    # per-layer KV bits
    layer_kv_bits = [16] * arch.num_layers
    for spec in plan.layers:
        if spec.layer_idx < arch.num_layers:
            layer_kv_bits[spec.layer_idx] = spec.kv_bits

    weight = compute_weight_memory(arch, plan)
    kv_per_layer = compute_kv_memory_per_layer(
        arch, layer_kv_bits, hardware.target_seq_len, hardware.max_batch_size
    )
    kv_total = sum(kv_per_layer)
    activation = compute_activation_memory(
        arch, hardware.target_seq_len, hardware.max_batch_size
    )

    # 系统开销: CUDA context / Metal context + 碎片
    overhead = 0.5
    total = weight["total_gb"] + kv_total + activation + overhead

    return MemoryEstimate(
        weight_gb=weight["total_gb"],
        kv_cache_gb=kv_total,
        activation_gb=activation,
        overhead_gb=overhead,
        total_gb=total,
        budget_gb=hardware.peak_memory_gb,
        within_budget=total <= hardware.peak_memory_gb,
    )


def compute_memory_breakdown_report(
    arch: ModelArchConfig,
    plan: QuantPlan,
    hardware: HardwareConfig,
) -> dict:
    """生成详细的内存分析报告, 包含 per-layer 和 per-component."""
    weight = compute_weight_memory(arch, plan)
    mem = compute_total_memory(arch, plan, hardware)

    # FP16 baseline 对比
    from ..core.types import QuantPlan as QP, LayerQuantSpec as LS
    fp16_plan = QP(layers=[LS(i, 16, 16) for i in range(arch.num_layers)])
    fp16_mem = compute_total_memory(arch, fp16_plan, hardware)

    return {
        "current": {
            "weight_gb": mem.weight_gb,
            "kv_cache_gb": mem.kv_cache_gb,
            "activation_gb": mem.activation_gb,
            "overhead_gb": mem.overhead_gb,
            "total_gb": mem.total_gb,
            "within_budget": mem.within_budget,
            "budget_gb": mem.budget_gb,
        },
        "fp16_baseline": {
            "weight_gb": fp16_mem.weight_gb,
            "kv_cache_gb": fp16_mem.kv_cache_gb,
            "total_gb": fp16_mem.total_gb,
        },
        "compression": {
            "weight_ratio": mem.weight_gb / fp16_mem.weight_gb if fp16_mem.weight_gb > 0 else 1.0,
            "kv_ratio": mem.kv_cache_gb / fp16_mem.kv_cache_gb if fp16_mem.kv_cache_gb > 0 else 1.0,
            "total_ratio": mem.total_gb / fp16_mem.total_gb if fp16_mem.total_gb > 0 else 1.0,
        },
        "per_layer_weight": weight["per_layer_detail"],
        "h_fp16_kb": compute_h_kb_per_token(arch, 16),
        "h_quantized_kb": compute_h_kb_per_token(
            arch, int(sum(s.kv_bits for s in plan.layers) / max(len(plan.layers), 1))
        ) if plan.layers else compute_h_kb_per_token(arch, 16),
    }
