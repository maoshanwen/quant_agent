#!/usr/bin/env python
"""验证残差量化 (Residual Quantization) 效果.

思路: W ≈ dequant(Q1) + dequant(Q2)
  Q1 = 4bit 量化 (主分量)
  Q2 = kbit 量化残差 (残差分量, range 小得多)
  推理: 先加后乘 — 两个分量 FP16 相加, 再做一次 matmul

对比:
  1. 标准 4bit RTN (baseline)
  2. 残差量化 4+1, 4+2, 4+4
  3. 稀疏残差: 4bit + top-p% 残差 FP16
  4. 组合: 稀疏 outlier 摘除 + 残差量化

Usage:
    python scripts/verify_residual_quant.py \
        --model /path/to/fp16_model \
        --layers 0 1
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
logger = logging.getLogger("residual_quant")


def quantize_symmetric(w: torch.Tensor, bits: int, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric quantization, return (dequantized, scales)."""
    out_f, in_f = w.shape
    pad = (group_size - in_f % group_size) % group_size
    if pad:
        w_work = F.pad(w, (0, pad))
    else:
        w_work = w
    n_groups = w_work.shape[1] // group_size
    w_g = w_work.reshape(out_f, n_groups, group_size)

    max_q = 2 ** (bits - 1) - 1  # 4bit: 7, 2bit: 1, 1bit: 0
    if max_q == 0:
        # 1-bit: {-1, 0} or {-1, 1}? Use sign quantization
        signs = w_g.sign()
        amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        w_recon = signs * amax
        scales = amax.squeeze(-1)
    else:
        amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = amax / max_q
        q = (w_g / scale).round().clamp(-max_q - 1, max_q)
        w_recon = q * scale
        scales = scale.squeeze(-1)

    return w_recon.reshape(out_f, -1)[:, :in_f], scales


def analyze_methods(w: torch.Tensor, group_size: int = 128) -> list[dict]:
    """Compare various quantization strategies."""
    out_f, in_f = w.shape
    total_elements = out_f * in_f
    n_groups_per_row = math.ceil(in_f / group_size)
    total_groups = out_f * n_groups_per_row

    results = []

    # === Baseline: standard 4-bit ===
    w_q4, scales_4 = quantize_symmetric(w, bits=4, group_size=group_size)
    mse_baseline = ((w - w_q4) ** 2).mean().item()
    bits_baseline = 4.0 + 16.0 * total_groups / total_elements  # weight + scales
    results.append({
        "method": "4bit RTN (baseline)",
        "mse": mse_baseline,
        "mse_reduction": 0.0,
        "total_bits": bits_baseline,
        "extra_bits": 0.0,
    })

    # === Residual quantization: 4bit + kbit ===
    R = w - w_q4  # residual
    r_range = R.abs().max().item()

    for res_bits in [1, 2, 3, 4]:
        w_r, scales_r = quantize_symmetric(R, bits=res_bits, group_size=group_size)
        w_recon = w_q4 + w_r
        mse = ((w - w_recon) ** 2).mean().item()
        extra = res_bits + 16.0 * total_groups / total_elements  # residual weight + scales
        total = bits_baseline + extra
        results.append({
            "method": f"4bit + {res_bits}bit residual",
            "mse": mse,
            "mse_reduction": 1.0 - mse / mse_baseline,
            "total_bits": total,
            "extra_bits": extra,
        })

    # === Sparse residual: 4bit + top-p% residual in FP16 ===
    R_flat = R.abs().reshape(-1)
    for pct in [0.1, 0.5, 1.0, 2.0]:
        n_top = max(1, int(total_elements * pct / 100.0))
        threshold = torch.topk(R_flat, n_top).values[-1].item()
        mask = R.abs() >= threshold
        n_actual = mask.sum().item()

        w_recon = w_q4.clone()
        w_recon[mask] = w[mask]  # restore top-p% residual to FP16

        mse = ((w - w_recon) ** 2).mean().item()
        # 23 bits per sparse element (7bit group offset + 16bit value)
        extra = n_actual * 23.0 / total_elements
        total = bits_baseline + extra

        results.append({
            "method": f"4bit + sparse top{pct}% FP16",
            "mse": mse,
            "mse_reduction": 1.0 - mse / mse_baseline,
            "total_bits": total,
            "extra_bits": extra,
        })

    # === 组合: 稀疏 outlier 摘除 + 残差量化 ===
    # 先摘 outlier, 再 4bit, 再 2bit 残差
    for pct in [0.1, 0.5]:
        n_top = max(1, int(total_elements * pct / 100.0))
        w_abs_flat = w.abs().reshape(-1)
        threshold = torch.topk(w_abs_flat, n_top).values[-1].item()
        outlier_mask = w.abs() >= threshold
        n_outliers = outlier_mask.sum().item()

        w_clean = w.clone()
        w_clean[outlier_mask] = 0.0

        w_q4_clean, _ = quantize_symmetric(w_clean, bits=4, group_size=group_size)
        R_clean = w_clean - w_q4_clean
        w_r_clean, _ = quantize_symmetric(R_clean, bits=2, group_size=group_size)

        w_recon = w_q4_clean + w_r_clean
        w_recon[outlier_mask] = w[outlier_mask]  # restore outliers

        mse = ((w - w_recon) ** 2).mean().item()
        extra_outlier = n_outliers * 23.0 / total_elements
        extra_residual = 2.0 + 16.0 * total_groups / total_elements
        extra = extra_outlier + extra_residual
        total = bits_baseline + extra

        results.append({
            "method": f"sparse{pct}% + 4bit + 2bit res",
            "mse": mse,
            "mse_reduction": 1.0 - mse / mse_baseline,
            "total_bits": total,
            "extra_bits": extra,
        })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1])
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

    # Aggregate results across all modules
    method_stats = {}

    for layer_idx in args.layers:
        logger.info(f"=== Layer {layer_idx} ===")
        layer = model.model.layers[layer_idx]

        for mod_name in modules_to_check:
            parts = mod_name.split(".")
            mod = layer
            for p in parts:
                mod = getattr(mod, p)

            w = mod.weight.data.float()
            label = f"L{layer_idx}.{mod_name}"
            results = analyze_methods(w, group_size=args.group_size)

            for r in results:
                method = r["method"]
                if method not in method_stats:
                    method_stats[method] = {
                        "mse_reductions": [], "total_bits": [], "extra_bits": [],
                        "mse_vals": [],
                    }
                method_stats[method]["mse_reductions"].append(r["mse_reduction"])
                method_stats[method]["total_bits"].append(r["total_bits"])
                method_stats[method]["extra_bits"].append(r["extra_bits"])
                method_stats[method]["mse_vals"].append(r["mse"])

            logger.info(f"  {label} {list(w.shape)}")
            for r in results:
                logger.info(f"    {r['method']:<30} MSE={r['mse']:.2e}  "
                           f"↓{r['mse_reduction']*100:5.1f}%  "
                           f"bits={r['total_bits']:.3f} (+{r['extra_bits']:.3f})")

    del model
    import gc; gc.collect()

    # Summary table
    print("\n" + "=" * 90)
    print(f"Residual Quantization Analysis  (avg over {len(args.layers)} layers × "
          f"{len(modules_to_check)} modules)")
    print("=" * 90)
    print(f"  {'Method':<35} {'MSE↓%':>7} {'bits':>7} {'extra':>7}  {'效率(MSE↓/bit)':>14}")
    print("-" * 90)

    baseline_mse = sum(method_stats["4bit RTN (baseline)"]["mse_vals"]) / len(
        method_stats["4bit RTN (baseline)"]["mse_vals"])

    for method in method_stats:
        s = method_stats[method]
        avg_red = sum(s["mse_reductions"]) / len(s["mse_reductions"]) * 100
        avg_bits = sum(s["total_bits"]) / len(s["total_bits"])
        avg_extra = sum(s["extra_bits"]) / len(s["extra_bits"])
        efficiency = avg_red / max(avg_extra, 0.001) if avg_extra > 0 else 0
        print(f"  {method:<35} {avg_red:6.1f}% {avg_bits:7.3f} {avg_extra:7.3f}  "
              f"{efficiency:10.1f}%/bit")

    print("=" * 90)
    print()
    print("  效率 = MSE降低% / 额外bits  (越高越好, 表示每多花1bit能降多少MSE%)")
    print()


if __name__ == "__main__":
    main()
