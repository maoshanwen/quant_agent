#!/usr/bin/env python
"""验证 sparse outlier 校正效果 ("量化锐化").

核心思路: outlier 元素撑大了 group scale, 导致 98% 正常元素精度损失.
摘除 outlier → scale 缩小 → 正常元素精度大幅提升.

对比:
  1. 标准 RTN 4-bit (baseline)
  2. 摘除 top-p% outlier 后量化, outlier 存 FP16 (sparse correction)

Usage:
    python scripts/verify_sparse_outlier.py \
        --model /path/to/fp16_model \
        --layers 0 1 \
        --outlier-pct 0.5 1.0 2.0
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
logger = logging.getLogger("sparse_outlier")


def quantize_rtn_symmetric(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Standard RTN symmetric 4-bit, return dequantized weight."""
    out_f, in_f = w.shape
    if in_f % group_size != 0:
        pad = group_size - (in_f % group_size)
        w_work = F.pad(w, (0, pad))
    else:
        w_work = w
    n_groups = w_work.shape[1] // group_size
    w_g = w_work.reshape(out_f, n_groups, group_size)
    amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = (w_g / scale).round().clamp(-8, 7)
    w_recon = (q * scale).reshape(out_f, -1)[:, :in_f]
    return w_recon, scale.squeeze(-1)  # [out, n_groups]


def quantize_with_outlier_split(w: torch.Tensor, group_size: int = 128,
                                 outlier_pct: float = 1.0) -> dict:
    """摘除 outlier 元素后量化, outlier 存 FP16.

    Returns dict with reconstructed weight, stats, etc.
    """
    out_f, in_f = w.shape
    total_elements = out_f * in_f

    # 找 outlier: 按绝对值取 top-p%
    w_flat = w.abs().reshape(-1)
    n_outliers = max(1, int(total_elements * outlier_pct / 100.0))
    threshold = torch.topk(w_flat, n_outliers).values[-1].item()

    outlier_mask = w.abs() >= threshold  # [out, in]
    n_actual = outlier_mask.sum().item()

    # 摘除 outlier, 用 0 填充 (不影响 group scale)
    w_clean = w.clone()
    w_clean[outlier_mask] = 0.0

    # 量化 clean weight
    w_recon_clean, scales_clean = quantize_rtn_symmetric(w_clean, group_size)

    # 恢复 outlier: 用原始 FP16 值
    w_recon = w_recon_clean.clone()
    w_recon[outlier_mask] = w[outlier_mask]

    # 对比: 标准量化
    w_recon_std, scales_std = quantize_rtn_symmetric(w, group_size)

    # MSE
    mse_std = ((w - w_recon_std) ** 2).mean().item()
    mse_sparse = ((w - w_recon) ** 2).mean().item()

    # scale 统计
    scale_ratio = (scales_std / scales_clean.clamp(min=1e-8))

    # 额外存储: 每个 outlier 需要 index (行+列各16bit) + value (16bit) = 48 bits
    # 更紧凑: group 内 index (7bit for gs=128) + 行内 group idx + value
    # 简单算: per outlier = 32 bits (index) + 16 bits (value) = 48 bits
    extra_bits_per_param = n_actual * 48.0 / total_elements

    # 非 outlier 元素的 MSE 对比
    normal_mask = ~outlier_mask
    mse_normal_std = ((w[normal_mask] - w_recon_std[normal_mask]) ** 2).mean().item()
    mse_normal_sparse = ((w[normal_mask] - w_recon_clean[normal_mask]) ** 2).mean().item()

    return {
        "mse_std": mse_std,
        "mse_sparse": mse_sparse,
        "mse_reduction": 1.0 - mse_sparse / max(mse_std, 1e-15),
        "mse_normal_std": mse_normal_std,
        "mse_normal_sparse": mse_normal_sparse,
        "normal_mse_reduction": 1.0 - mse_normal_sparse / max(mse_normal_std, 1e-15),
        "n_outliers": n_actual,
        "outlier_pct_actual": n_actual / total_elements * 100,
        "extra_bits": extra_bits_per_param,
        "scale_reduction_mean": (1.0 - 1.0/scale_ratio).mean().item(),
        "scale_reduction_max": (1.0 - 1.0/scale_ratio).max().item(),
        "threshold": threshold,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--outlier-pct", type=float, nargs="+",
                        default=[0.1, 0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM
    logger.info(f"Loading model from {args.model} (CPU, fp16)")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True,
    )

    modules_to_check = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]

    all_results = []

    for layer_idx in args.layers:
        logger.info(f"=== Layer {layer_idx} ===")
        layer = model.model.layers[layer_idx]

        for mod_name in modules_to_check:
            parts = mod_name.split(".")
            mod = layer
            for p in parts:
                mod = getattr(mod, p)

            w = mod.weight.data.float()
            label = f"layer{layer_idx}.{mod_name}"
            logger.info(f"  {mod_name} {list(w.shape)}")

            for pct in args.outlier_pct:
                res = quantize_with_outlier_split(
                    w, group_size=args.group_size, outlier_pct=pct)
                res["label"] = label
                res["outlier_pct_target"] = pct
                all_results.append(res)

                logger.info(
                    f"    p={pct:5.1f}%: "
                    f"MSE {res['mse_std']:.2e}→{res['mse_sparse']:.2e} "
                    f"(total -{res['mse_reduction']*100:.1f}%, "
                    f"normal -{res['normal_mse_reduction']*100:.1f}%) "
                    f"scale↓{res['scale_reduction_mean']*100:.0f}% "
                    f"+{res['extra_bits']:.3f} bits"
                )

    del model
    import gc; gc.collect()

    # Summary table
    print("\n" + "=" * 110)
    print("Sparse Outlier Correction ('量化锐化')  —  RTN 4-bit symmetric, gs=128")
    print("=" * 110)

    pcts = args.outlier_pct
    header = f"  {'Module':<30}"
    for pct in pcts:
        header += f" |  p={pct}%{'':>8}"
    print(header)

    subheader = f"  {'':30}"
    for _ in pcts:
        subheader += f" | MSE↓%  norm↓% +bits"
    print(subheader)
    print("-" * 110)

    labels_seen = []
    for res in all_results:
        if res["label"] not in labels_seen:
            labels_seen.append(res["label"])

    for label in labels_seen:
        row = f"  {label:<30}"
        for pct in pcts:
            match = [r for r in all_results
                     if r["label"] == label and r["outlier_pct_target"] == pct]
            if match:
                r = match[0]
                row += f" | {r['mse_reduction']*100:5.1f}  {r['normal_mse_reduction']*100:5.1f}  {r['extra_bits']:.3f}"
            else:
                row += f" |   -      -      -  "
        print(row)

    print("=" * 110)
    print()
    print("  MSE↓%   = total MSE reduction (including outlier elements recovered to FP16)")
    print("  norm↓%  = MSE reduction for non-outlier elements only (the 'sharpening' effect)")
    print("  +bits   = extra bits/param for storing outlier index+value")
    print()

    # bits summary
    print("  Effective bits comparison:")
    print(f"    AWQ W4G128 (asymmetric):  4.156 bits/param")
    for pct in pcts:
        extra = pct / 100.0 * 48.0
        total = 4.0 + 16/128 + extra  # 4bit + scale + outlier
        print(f"    Atomic sparse p={pct}%:      {total:.3f} bits/param  (+{extra:.3f} from outliers)")
    print()


if __name__ == "__main__":
    main()
