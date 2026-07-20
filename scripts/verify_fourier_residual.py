#!/usr/bin/env python
"""验证量化残差的频域能量分布.

核心问题: 4-bit 量化残差 R = W_fp16 - dequant(W_4bit) 的能量
是否集中在低频? 如果是, 用少量傅里叶系数就能恢复大部分误差.

Usage:
    python scripts/verify_fourier_residual.py \
        --model /path/to/fp16_model \
        --layers 0 1          # 只看前 2 层, 快速验证
        --topK 4 8 16 32
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("fourier_verify")


def quantize_rtn_4bit(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """RTN symmetric 4-bit quantize then dequantize, return reconstructed weight."""
    out_f, in_f = w.shape
    n_groups = (in_f + group_size - 1) // group_size
    w_pad = w
    if in_f % group_size != 0:
        pad = group_size - (in_f % group_size)
        w_pad = F.pad(w, (0, pad))

    w_grouped = w_pad.reshape(out_f, n_groups, group_size)
    max_val = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_val / 7.0  # symmetric 4-bit: [-7, 7]
    q = (w_grouped / scale).round().clamp(-8, 7)
    w_recon = (q * scale).reshape(out_f, -1)[:, :in_f]
    return w_recon


def analyze_residual_fft(w: torch.Tensor, w_recon: torch.Tensor,
                         top_ks: list[int], label: str) -> dict:
    """Analyze FFT energy distribution of quantization residual."""
    R = (w - w_recon).float()  # [out, in]
    out_f, in_f = R.shape

    fft_R = torch.fft.rfft(R, dim=1)  # [out, in//2+1]
    power = fft_R.abs() ** 2  # power spectrum per row

    total_energy = power.sum(dim=1)  # [out]
    total_mse = (R ** 2).mean(dim=1)  # [out]

    results = {"label": label, "shape": list(R.shape),
               "residual_mse": total_mse.mean().item(),
               "residual_max": R.abs().max().item()}

    for K in top_ks:
        if K >= power.shape[1]:
            K = power.shape[1] - 1
        topk_energy = power[:, :K+1].sum(dim=1)
        ratio = (topk_energy / total_energy.clamp(min=1e-12))
        results[f"top{K}_energy_ratio_mean"] = ratio.mean().item()
        results[f"top{K}_energy_ratio_p25"] = ratio.quantile(0.25).item()
        results[f"top{K}_energy_ratio_p50"] = ratio.median().item()
        results[f"top{K}_energy_ratio_p75"] = ratio.quantile(0.75).item()

        # 用 topK 频率重建残差, 算 recovered MSE
        fft_masked = torch.zeros_like(fft_R)
        fft_masked[:, :K+1] = fft_R[:, :K+1]
        R_recovered = torch.fft.irfft(fft_masked, n=in_f, dim=1)
        recovered_mse = ((R - R_recovered) ** 2).mean(dim=1)
        mse_reduction = 1.0 - (recovered_mse / total_mse.clamp(min=1e-12))
        results[f"top{K}_mse_reduction_mean"] = mse_reduction.mean().item()

        extra_bits = K * 2 * 16 / in_f
        results[f"top{K}_extra_bits_per_param"] = extra_bits

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--topK", type=int, nargs="+", default=[4, 8, 16, 32, 64])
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
        logger.info(f"--- Layer {layer_idx} ---")
        layer = model.model.layers[layer_idx]

        for mod_name in modules_to_check:
            parts = mod_name.split(".")
            mod = layer
            for p in parts:
                mod = getattr(mod, p)

            w = mod.weight.data.float()
            w_recon = quantize_rtn_4bit(w, group_size=args.group_size)
            label = f"layer{layer_idx}.{mod_name}"
            res = analyze_residual_fft(w, w_recon, args.topK, label)
            all_results.append(res)

            mse = res["residual_mse"]
            logger.info(f"  {mod_name} {list(w.shape)}  residual_MSE={mse:.6f}")
            for K in args.topK:
                ratio = res.get(f"top{K}_energy_ratio_mean", 0)
                mse_red = res.get(f"top{K}_mse_reduction_mean", 0)
                extra = res.get(f"top{K}_extra_bits_per_param", 0)
                logger.info(f"    K={K:3d}: energy={ratio:.4f}  "
                            f"MSE_reduction={mse_red:.4f}  "
                            f"extra_bits={extra:.4f}")

    del model
    import gc; gc.collect()

    # summary table
    print("\n" + "=" * 100)
    print("Fourier Residual Energy Analysis  (RTN 4-bit symmetric, gs=128)")
    print("=" * 100)
    print(f"  {'Module':<35} {'Shape':<16} "
          + "  ".join(f"K={K:>3}" for K in args.topK))
    print(f"  {'':35} {'':16} "
          + "  ".join(f"{'eng  mse%':>9}" for _ in args.topK))
    print("-" * 100)
    for res in all_results:
        shape_str = f"{res['shape'][0]}x{res['shape'][1]}"
        parts = [f"  {res['label']:<35} {shape_str:<16}"]
        for K in args.topK:
            eng = res.get(f"top{K}_energy_ratio_mean", 0)
            mse_r = res.get(f"top{K}_mse_reduction_mean", 0)
            parts.append(f"{eng:.2f}/{mse_r:.2f}")
        print("  ".join(parts))
    print("=" * 100)
    print(f"\n  Extra bits/param:  " +
          "  ".join(f"K={K}: +{K*2*16/5120:.3f}" for K in args.topK))
    print()


if __name__ == "__main__":
    main()
