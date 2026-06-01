"""模型架构解析与参数计算.

参考 kvsim_cli/kvsim/kv_calc.py 的多架构支持模式，
覆盖 MHA / GQA / MLA+DSA / Hybrid GQA / CSA+HCA 五种注意力架构。
面向量化场景：关注每层参数量、层类型、可量化组件、FLOPs 分拆。
"""

from __future__ import annotations

import json
import logging
import math
from enum import Enum
from pathlib import Path
from typing import Optional

from ..config.schema import ModelArchConfig

logger = logging.getLogger(__name__)


# ============================================================
# 精度与字节
# ============================================================

BYTES_PER_PARAM = {16: 2.0, 8: 1.0, 4: 0.5, 3: 0.375, 2: 0.25}


def bits_to_bytes(bits: int) -> float:
    return BYTES_PER_PARAM.get(bits, bits / 8)


class AttentionType(Enum):
    MHA = "mha"
    GQA = "gqa"
    MLA_DSA = "mla_dsa"
    HYBRID_GQA = "hybrid_gqa"
    CSA_HCA = "csa_hca"


# ============================================================
# HF config 解析
# ============================================================

def detect_attention_type(cfg: dict) -> AttentionType:
    """从 HF config.json 自动检测注意力架构类型."""
    if cfg.get("kv_lora_rank") is not None:
        if cfg.get("n_csa") is not None:
            return AttentionType.CSA_HCA
        return AttentionType.MLA_DSA
    if cfg.get("n_linear_layers") is not None or cfg.get("linear_attention"):
        return AttentionType.HYBRID_GQA
    kv_heads = cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 32))
    num_heads = cfg.get("num_attention_heads", 32)
    if kv_heads < num_heads:
        return AttentionType.GQA
    return AttentionType.MHA


def parse_hf_config(model_path: str) -> Optional[ModelArchConfig]:
    """从 HuggingFace model config.json 解析架构参数."""
    config_path = Path(model_path) / "config.json"
    if not config_path.exists():
        logger.warning(f"config.json not found at {config_path}")
        return None

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    num_heads = cfg.get("num_attention_heads", 32)
    hidden = cfg.get("hidden_size", 4096)
    head_dim = cfg.get("head_dim", hidden // num_heads)

    return ModelArchConfig(
        model_name_or_path=model_path,
        num_layers=cfg.get("num_hidden_layers", 32),
        hidden_size=hidden,
        num_heads=num_heads,
        num_kv_heads=cfg.get("num_key_value_heads", num_heads),
        head_dim=head_dim,
        intermediate_size=cfg.get("intermediate_size", 14336),
        vocab_size=cfg.get("vocab_size", 128256),
        num_experts=cfg.get("num_local_experts"),
        experts_per_tok=cfg.get("num_experts_per_tok"),
        moe_intermediate_size=cfg.get("moe_intermediate_size"),
        kv_lora_rank=cfg.get("kv_lora_rank"),
        qk_rope_dim=cfg.get("qk_rope_head_dim"),
    )


# ============================================================
# 每层参数量
# ============================================================

def compute_attention_params(arch: ModelArchConfig) -> dict[str, int]:
    """注意力层参数量 (单层)."""
    H = arch.hidden_size
    heads = arch.num_heads
    kv_heads = arch.num_kv_heads
    hd = arch.head_dim

    if arch.kv_lora_rank is not None:
        # MLA: Q 有 low-rank, KV 压缩
        qk_nope_dim = hd - (arch.qk_rope_dim or 64)
        rope_dim = arch.qk_rope_dim or 64
        q_a = H * (arch.kv_lora_rank or 512)  # q_down_proj
        q_b = (arch.kv_lora_rank or 512) * heads * hd  # q_up_proj
        kv_a = H * ((arch.kv_lora_rank or 512) + rope_dim)
        kv_b = (arch.kv_lora_rank or 512) * heads * (qk_nope_dim + hd)
        o_proj = heads * hd * H
        return {
            "q_proj": q_a + q_b,
            "k_proj": kv_a,
            "v_proj": kv_b,
            "o_proj": o_proj,
            "total": q_a + q_b + kv_a + kv_b + o_proj,
        }

    # 标准 MHA / GQA
    q_proj = H * heads * hd
    k_proj = H * kv_heads * hd
    v_proj = H * kv_heads * hd
    o_proj = heads * hd * H
    return {
        "q_proj": q_proj,
        "k_proj": k_proj,
        "v_proj": v_proj,
        "o_proj": o_proj,
        "total": q_proj + k_proj + v_proj + o_proj,
    }


def compute_ffn_params(arch: ModelArchConfig, layer_idx: int) -> dict[str, int]:
    """FFN/MLP 参数量 (单层), 区分 dense 和 MoE."""
    H = arch.hidden_size
    inter = arch.intermediate_size

    is_moe = (
        arch.num_experts is not None
        and arch.layer_types is not None
        and layer_idx < len(arch.layer_types)
        and arch.layer_types[layer_idx] == "moe"
    ) or (arch.num_experts is not None and arch.layer_types is None)

    if is_moe and arch.moe_intermediate_size and arch.num_experts:
        # 参考 kvsim: (experts_per_tok + n_shared) × 3 × H × moe_inter
        moe_inter = arch.moe_intermediate_size
        n_experts = arch.num_experts
        # 全部 expert 参数 (量化时需要全部量化, 不是只量化 active 的)
        gate_proj = H * moe_inter * n_experts
        up_proj = H * moe_inter * n_experts
        down_proj = moe_inter * H * n_experts
        router = H * n_experts
        # shared expert (部分模型有)
        shared_gate = H * inter  # 共享 expert 用 dense intermediate
        shared_up = H * inter
        shared_down = inter * H
        return {
            "gate_proj": gate_proj,
            "up_proj": up_proj,
            "down_proj": down_proj,
            "router": router,
            "shared_gate": shared_gate,
            "shared_up": shared_up,
            "shared_down": shared_down,
            "total": gate_proj + up_proj + down_proj + router,
            "total_with_shared": gate_proj + up_proj + down_proj + router + shared_gate + shared_up + shared_down,
        }

    # Dense FFN (SwiGLU: gate + up + down)
    gate_proj = H * inter
    up_proj = H * inter
    down_proj = inter * H
    return {
        "gate_proj": gate_proj,
        "up_proj": up_proj,
        "down_proj": down_proj,
        "router": 0,
        "shared_gate": 0, "shared_up": 0, "shared_down": 0,
        "total": gate_proj + up_proj + down_proj,
        "total_with_shared": gate_proj + up_proj + down_proj,
    }


def compute_moe_active_params(arch: ModelArchConfig) -> int:
    """MoE 模型单次前向的活跃 FFN 参数量 (per layer).

    参考 kvsim: (experts_per_tok + n_shared) × 3 × H × moe_intermediate
    """
    if not arch.num_experts or not arch.experts_per_tok:
        return 3 * arch.hidden_size * arch.intermediate_size

    H = arch.hidden_size
    moe_inter = arch.moe_intermediate_size or arch.intermediate_size
    n_active = arch.experts_per_tok
    n_shared = 1  # 大多数 MoE 模型有 1 个 shared expert
    active_ffn = (n_active + n_shared) * 3 * H * moe_inter
    router = H * arch.num_experts
    return active_ffn + router


def compute_layer_params(arch: ModelArchConfig, layer_idx: int) -> dict[str, int]:
    """计算单层总参数量."""
    attn = compute_attention_params(arch)
    ffn = compute_ffn_params(arch, layer_idx)
    # LayerNorm: 2 × hidden_size × 2 (RMSNorm weight only = hidden_size per norm)
    norm = 2 * arch.hidden_size
    total = attn["total"] + ffn["total"] + norm
    return {
        **{f"attn_{k}": v for k, v in attn.items()},
        **{f"ffn_{k}": v for k, v in ffn.items()},
        "norm": norm,
        "total": total,
    }


def compute_embedding_params(arch: ModelArchConfig) -> dict[str, int]:
    """Embedding 和 LM head 参数量."""
    embed = arch.vocab_size * arch.hidden_size
    lm_head = arch.vocab_size * arch.hidden_size  # 部分模型 tied weights
    return {"embed": embed, "lm_head": lm_head, "total": embed + lm_head}


def compute_total_params(arch: ModelArchConfig) -> int:
    """模型总参数量 (全部参数, 含非活跃 expert)."""
    embed_params = compute_embedding_params(arch)["total"]
    layer_params = sum(
        compute_layer_params(arch, i)["total"] for i in range(arch.num_layers)
    )
    return embed_params + layer_params


def compute_active_params(arch: ModelArchConfig) -> int:
    """模型活跃参数量 (MoE 只计 active expert)."""
    embed_params = compute_embedding_params(arch)["total"]
    attn_per_layer = compute_attention_params(arch)["total"]
    ffn_active_per_layer = compute_moe_active_params(arch)
    norm_per_layer = 2 * arch.hidden_size
    layer_active = (attn_per_layer + ffn_active_per_layer + norm_per_layer) * arch.num_layers
    return embed_params + layer_active


# ============================================================
# FLOPs 分拆 — 参考 kvsim compute_arch_stats()
# ============================================================

def compute_flops_breakdown(arch: ModelArchConfig) -> dict[str, float]:
    """分拆每 token 的 FLOPs 为 linear_const + pos_coef × position.

    参考 kvsim_cli/kvsim/kv_calc.py compute_arch_stats():
    - linear_const: 与位置无关的 FLOPs (线性层前向 + 后向 ≈ 2 × params)
    - pos_coef: 与位置线性增长的 FLOPs (attention score 计算)

    Returns:
        {linear_const_gflops, pos_coef_gflops, total_gflops_at_seq}
    """
    H = arch.hidden_size
    L = arch.num_layers
    heads = arch.num_heads
    kv_heads = arch.num_kv_heads
    hd = arch.head_dim

    # Attention projections (per layer)
    if arch.kv_lora_rank is not None:
        # MLA
        rope_dim = arch.qk_rope_dim or 64
        q_lora = arch.kv_lora_rank or 512
        qk_nope_dim = hd - rope_dim
        q_proj_flops = H * q_lora + q_lora * heads * hd
        kv_proj_flops = H * (q_lora + rope_dim) + q_lora * heads * (qk_nope_dim + hd)
        o_proj_flops = heads * hd * H
        attn_proj_per_layer = q_proj_flops + kv_proj_flops + o_proj_flops
    else:
        # MHA/GQA
        q_proj_flops = H * heads * hd
        k_proj_flops = H * kv_heads * hd
        v_proj_flops = H * kv_heads * hd
        o_proj_flops = heads * hd * H
        attn_proj_per_layer = q_proj_flops + k_proj_flops + v_proj_flops + o_proj_flops

    # FFN (active params)
    ffn_active_per_layer = compute_moe_active_params(arch)

    # LM head
    lm_head_flops = arch.vocab_size * H

    # linear_const = 2 × (全部线性层参数前向)
    linear_params = (attn_proj_per_layer + ffn_active_per_layer) * L + lm_head_flops
    linear_const = 2 * linear_params / 1e9  # GFLOPs

    # pos_coef: attention score QK^T + softmax×V, 随 position 线性增长
    # 每个 head: 2 × head_dim × position (QK^T) + 2 × head_dim × position (AV)
    # 对 GQA: Q 有 num_heads 个, 但 KV 只有 kv_heads 个
    # 实际: 2 × num_heads × head_dim × 2 = 4 × num_heads × head_dim per position per layer
    if arch.kv_lora_rank is not None:
        # MLA: absorbed attention, pos_coef 取决于 latent dim
        mla_dim = (arch.kv_lora_rank or 512) + (arch.qk_rope_dim or 64)
        pos_coef = 2 * heads * mla_dim * L / 1e9
    else:
        pos_coef = 4 * heads * hd * L / 1e9

    return {
        "linear_const_gflops": linear_const,
        "pos_coef_gflops": pos_coef,
        "attn_proj_per_layer": attn_proj_per_layer,
        "ffn_active_per_layer": ffn_active_per_layer,
    }


def compute_gflops_at_position(arch: ModelArchConfig, avg_position: int) -> float:
    """在给定平均位置处的 GFLOPs/token.

    G(pos) = linear_const + pos_coef × pos
    """
    breakdown = compute_flops_breakdown(arch)
    return breakdown["linear_const_gflops"] + breakdown["pos_coef_gflops"] * avg_position
