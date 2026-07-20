#!/usr/bin/env python
"""验证权重矩阵行间相似性 + 配对变换对量化精度的影响.

核心思路: 找到相似行, 做 sum/diff 变换后量化,
diff 行的 scale 大幅缩小 → 小值得以保留.

分析:
  1. 行间余弦相似度分布
  2. 贪心配对 vs 随机配对 vs 不配对, 量化 MSE 对比
  3. 不同配对比例 (top 10%, 25%, 50%, 100%) 的效果

Usage:
    python scripts/verify_row_pairing.py \
        --model /path/to/fp16_model --layers 0 1
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("row_pairing")


def quantize_sym_4bit(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Symmetric 4-bit quantize → dequantize."""
    out_f, in_f = w.shape
    pad = (group_size - in_f % group_size) % group_size
    if pad:
        w_work = F.pad(w, (0, pad))
    else:
        w_work = w
    n_groups = w_work.shape[1] // group_size
    w_g = w_work.reshape(out_f, n_groups, group_size)
    amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = (w_g / scale).round().clamp(-8, 7)
    return (q * scale).reshape(out_f, -1)[:, :in_f]


def greedy_pair_rows(w: torch.Tensor, max_pairs: int = None) -> list[tuple[int, int]]:
    """贪心配对: 找最相似的行对."""
    out_f = w.shape[0]
    if max_pairs is None:
        max_pairs = out_f // 2

    # 归一化行向量, 计算余弦相似度
    w_norm = F.normalize(w.float(), dim=1)
    # 分块计算避免 OOM (对大矩阵)
    block = min(out_f, 2048)
    sim_pairs = []

    for i in range(0, out_f, block):
        end_i = min(i + block, out_f)
        sim_block = w_norm[i:end_i] @ w_norm.T  # [block, out_f]
        for ri in range(end_i - i):
            row_idx = i + ri
            for rj in range(row_idx + 1, out_f):
                sim_pairs.append((sim_block[ri, rj].item(), row_idx, rj))

    # 按相似度降序排列
    sim_pairs.sort(key=lambda x: -x[0])

    used = set()
    pairs = []
    for sim, i, j in sim_pairs:
        if len(pairs) >= max_pairs:
            break
        if i not in used and j not in used:
            pairs.append((i, j))
            used.add(i)
            used.add(j)

    return pairs


def greedy_pair_rows_fast(w: torch.Tensor, max_pairs: int = None) -> list[tuple[int, int]]:
    """快速贪心配对: 用 top-k 近似避免 O(n²) 全量计算."""
    out_f = w.shape[0]
    if max_pairs is None:
        max_pairs = out_f // 2

    w_norm = F.normalize(w.float(), dim=1)

    # 对每行找最相似的 k 个候选
    k = min(32, out_f - 1)
    candidates = []

    block = 512
    for i in range(0, out_f, block):
        end_i = min(i + block, out_f)
        sim = w_norm[i:end_i] @ w_norm.T  # [block, out_f]
        # 排除自身
        for ri in range(end_i - i):
            sim[ri, i + ri] = -2.0
        topk_vals, topk_idx = sim.topk(k, dim=1)
        for ri in range(end_i - i):
            row_idx = i + ri
            for ki in range(k):
                j = topk_idx[ri, ki].item()
                s = topk_vals[ri, ki].item()
                if j > row_idx:  # avoid duplicates
                    candidates.append((s, row_idx, j))

    candidates.sort(key=lambda x: -x[0])

    used = set()
    pairs = []
    for sim_val, i, j in candidates:
        if len(pairs) >= max_pairs:
            break
        if i not in used and j not in used:
            pairs.append((i, j))
            used.add(i)
            used.add(j)

    return pairs


def eval_pairing(w: torch.Tensor, pairs: list[tuple[int, int]],
                 group_size: int = 128) -> dict:
    """评估配对变换对量化 MSE 的影响."""
    out_f, in_f = w.shape
    w_baseline = quantize_sym_4bit(w, group_size)
    mse_baseline = ((w - w_baseline) ** 2).mean().item()

    # 做 sum/diff 变换
    w_transformed = w.clone()
    paired_rows = set()
    for i, j in pairs:
        w_sum = (w[i] + w[j]) / 2.0  # 除2避免溢出, 恢复时乘2
        w_diff = (w[i] - w[j]) / 2.0
        w_transformed[i] = w_sum
        w_transformed[j] = w_diff
        paired_rows.add(i)
        paired_rows.add(j)

    # 量化变换后的矩阵
    w_t_quant = quantize_sym_4bit(w_transformed, group_size)

    # 恢复原始行顺序
    w_recovered = w_t_quant.clone()
    for i, j in pairs:
        w_recovered[i] = w_t_quant[i] + w_t_quant[j]  # sum + diff = row_i
        w_recovered[j] = w_t_quant[i] - w_t_quant[j]  # sum - diff = row_j

    mse_paired = ((w - w_recovered) ** 2).mean().item()

    # 分析 diff 行的 scale 缩小程度
    diff_scales = []
    orig_scales = []
    for i, j in pairs:
        diff_row = w_transformed[j]  # diff 行
        orig_row = w[j]
        diff_scale = diff_row.abs().max().item() / 7.0
        orig_scale = orig_row.abs().max().item() / 7.0
        diff_scales.append(diff_scale)
        orig_scales.append(orig_scale)

    if diff_scales:
        scale_ratios = [d / max(o, 1e-12) for d, o in zip(diff_scales, orig_scales)]
        avg_scale_ratio = sum(scale_ratios) / len(scale_ratios)
        min_scale_ratio = min(scale_ratios)
    else:
        avg_scale_ratio = 1.0
        min_scale_ratio = 1.0

    return {
        "mse_baseline": mse_baseline,
        "mse_paired": mse_paired,
        "mse_reduction": 1.0 - mse_paired / max(mse_baseline, 1e-15),
        "n_pairs": len(pairs),
        "paired_rows_pct": len(paired_rows) / out_f * 100,
        "avg_diff_scale_ratio": avg_scale_ratio,
        "min_diff_scale_ratio": min_scale_ratio,
        "extra_bits": 0.0,  # 不需要额外存储! 配对信息是元数据
    }


def analyze_similarity_distribution(w: torch.Tensor) -> dict:
    """分析行间余弦相似度分布."""
    out_f = w.shape[0]
    w_norm = F.normalize(w.float(), dim=1)

    # 采样计算 (大矩阵不做全量)
    n_sample = min(out_f, 1024)
    idx = torch.randperm(out_f)[:n_sample]
    w_sample = w_norm[idx]
    sim = w_sample @ w_norm.T  # [sample, out_f]

    # 排除自身
    for i, row_idx in enumerate(idx):
        sim[i, row_idx] = -2.0

    max_sim = sim.max(dim=1).values
    return {
        "max_sim_mean": max_sim.mean().item(),
        "max_sim_p50": max_sim.median().item(),
        "max_sim_p90": max_sim.quantile(0.9).item(),
        "max_sim_p99": max_sim.quantile(0.99).item(),
        "max_sim_max": max_sim.max().item(),
        "pct_above_0.9": (max_sim > 0.9).float().mean().item() * 100,
        "pct_above_0.8": (max_sim > 0.8).float().mean().item() * 100,
        "pct_above_0.5": (max_sim > 0.5).float().mean().item() * 100,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM
    logger.info(f"Loading model from {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True,
    )

    modules_to_check = [
        ("self_attn.q_proj", True),   # True = 大矩阵, 用 fast 配对
        ("self_attn.k_proj", False),
        ("self_attn.v_proj", False),
        ("self_attn.o_proj", True),
        ("mlp.gate_proj", True),
        ("mlp.up_proj", True),
        ("mlp.down_proj", True),
    ]

    all_results = []

    for layer_idx in args.layers:
        logger.info(f"=== Layer {layer_idx} ===")
        layer = model.model.layers[layer_idx]

        for mod_name, is_large in modules_to_check:
            parts = mod_name.split(".")
            mod = layer
            for p in parts:
                mod = getattr(mod, p)

            w = mod.weight.data.float()
            label = f"L{layer_idx}.{mod_name}"
            out_f = w.shape[0]

            logger.info(f"  {label} {list(w.shape)}")

            # 1. 相似度分布
            sim_stats = analyze_similarity_distribution(w)
            logger.info(f"    Similarity: mean_max={sim_stats['max_sim_mean']:.3f} "
                       f"p90={sim_stats['max_sim_p90']:.3f} "
                       f">0.9: {sim_stats['pct_above_0.9']:.1f}% "
                       f">0.8: {sim_stats['pct_above_0.8']:.1f}% "
                       f">0.5: {sim_stats['pct_above_0.5']:.1f}%")

            # 2. 配对实验 (不同比例)
            pair_fn = greedy_pair_rows_fast if is_large else greedy_pair_rows_fast
            for pair_pct in [10, 25, 50, 100]:
                max_pairs = int(out_f * pair_pct / 100 / 2)
                if max_pairs < 1:
                    continue
                pairs = pair_fn(w, max_pairs=max_pairs)
                res = eval_pairing(w, pairs, group_size=args.group_size)
                res["label"] = label
                res["pair_pct"] = pair_pct
                res.update(sim_stats)
                all_results.append(res)

                logger.info(f"    pair={pair_pct:3d}%: "
                           f"MSE {res['mse_baseline']:.2e}→{res['mse_paired']:.2e} "
                           f"↓{res['mse_reduction']*100:.1f}%  "
                           f"diff_scale↓{(1-res['avg_diff_scale_ratio'])*100:.0f}%  "
                           f"extra_bits=0")

    del model
    import gc; gc.collect()

    # Summary
    print("\n" + "=" * 100)
    print("Row Pairing Analysis — 'sum/diff 变换量化' (先加后乘)")
    print("=" * 100)
    print(f"  {'Module':<30} {'sim>0.9':>7} {'sim>0.5':>7} "
          f"| {'pair10%':>8} {'pair25%':>8} {'pair50%':>8} {'pair100%':>8}")
    print(f"  {'':30} {'':7} {'':7} "
          f"| {'MSE↓%':>8} {'MSE↓%':>8} {'MSE↓%':>8} {'MSE↓%':>8}")
    print("-" * 100)

    labels = []
    for r in all_results:
        if r["label"] not in labels:
            labels.append(r["label"])

    for label in labels:
        matches = [r for r in all_results if r["label"] == label]
        if not matches:
            continue
        sim09 = f"{matches[0]['pct_above_0.9']:.1f}%"
        sim05 = f"{matches[0]['pct_above_0.5']:.1f}%"
        parts = [f"  {label:<30} {sim09:>7} {sim05:>7} |"]
        for pct in [10, 25, 50, 100]:
            m = [r for r in matches if r["pair_pct"] == pct]
            if m:
                parts.append(f" {m[0]['mse_reduction']*100:6.1f}%")
            else:
                parts.append(f"      -")
        print(" ".join(parts))

    print("=" * 100)
    print("\n  注: 配对变换不需要额外 bits (配对表是元数据, 可忽略)")
    print("  MSE↓% = 相比标准 4-bit RTN 的 MSE 降低百分比")
    print()


if __name__ == "__main__":
    main()
