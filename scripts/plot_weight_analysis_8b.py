#!/usr/bin/env python3
"""Generate weight distribution analysis figures for Qwen3-8B.

Produces 3 figures matching paper captions:
  1. fig1_kurtosis_vs_depth.png  - excess kurtosis across layers by module type
  2. fig3_distribution_comparison.png - weight distribution: attention vs MLP
  3. fig6_qq_plot.png            - normal QQ plots: attention vs MLP down_proj

Usage:
    python scripts/plot_weight_analysis_8b.py --model /path/to/qwen3_8B \
        --output-dir docs/paper_wsq/figures
"""
from __future__ import annotations
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as sp_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
})

MODULES = {
    "q_proj": "Attn q_proj",
    "k_proj": "Attn k_proj",
    "v_proj": "Attn v_proj",
    "o_proj": "Attn o_proj",
    "gate_proj": "MLP gate_proj",
    "up_proj": "MLP up_proj",
    "down_proj": "MLP down_proj",
}

# Colors: attention = blue tones, MLP = red/orange tones
COLORS = {
    "q_proj": "#2196F3",
    "k_proj": "#42A5F5",
    "v_proj": "#64B5F6",
    "o_proj": "#90CAF9",
    "gate_proj": "#FF7043",
    "up_proj": "#FF8A65",
    "down_proj": "#E53935",
}


def group_normalize(w, gs=128):
    """Per-group normalize to [-1, 1]."""
    o, i = w.shape
    pad = (gs - i % gs) % gs
    if pad:
        w = F.pad(w, (0, pad))
    wg = w.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    return (wg / amax).reshape(o, -1)


def excess_kurtosis(w_norm, gs=128, sample=300, seed=0):
    """Mean excess kurtosis of group-normalized weights."""
    n_groups = w_norm.shape[0] * w_norm.shape[1] // gs
    rng = np.random.RandomState(seed)
    idx = rng.choice(n_groups, min(sample, n_groups), replace=False)
    ks = []
    flat = w_norm.reshape(-1, gs)
    for k in idx:
        ks.append(float(sp_stats.kurtosis(flat[k].numpy(), fisher=True)))
    return np.mean(ks), np.std(ks)


def get_module(layer, name):
    mod = layer
    for p in name.split("."):
        mod = getattr(mod, p)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--output-dir", default="docs/paper_wsq/figures")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    from transformers import AutoModelForCausalLM
    print(f"Loading {args.model} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True, low_cpu_mem_usage=True)
    model.eval()
    layers = model.model.layers
    n_layers = len(layers)
    print(f"Loaded {n_layers} layers")

    gs = args.group_size

    # ═══════ Figure 1: Excess kurtosis across layers ═══════
    print("Generating fig1_kurtosis_vs_depth.png ...")
    kurt_data = {}  # module_short -> list of (layer_idx, mean_kurt, std_kurt)
    for mn_short in MODULES:
        kurt_data[mn_short] = []

    for li in range(n_layers):
        layer = layers[li]
        for mn_short in MODULES:
            mod = get_module(layer, f"self_attn.{mn_short}" if mn_short.endswith("_proj") and mn_short[0] in "qkvo" else
                             f"mlp.{mn_short}" if mn_short.endswith("_proj") else mn_short)
            w = mod.weight.data.float()
            w_norm = group_normalize(w, gs)
            k_mean, k_std = excess_kurtosis(w_norm, gs)
            kurt_data[mn_short].append((li, k_mean, k_std))

    fig, ax = plt.subplots(figsize=(10, 3.5))
    for mn_short in MODULES:
        vals = kurt_data[mn_short]
        xs = [v[0] for v in vals]
        ys = [v[1] for v in vals]
        is_attn = mn_short[0] in "qkvo"
        marker = "o" if is_attn else "s"
        ms = 3 if is_attn else 4
        ax.scatter(xs, ys, c=COLORS[mn_short], marker=marker, s=ms*4,
                   label=MODULES[mn_short], alpha=0.8, edgecolors="none")

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Excess Kurtosis")
    ax.set_title(f"Excess kurtosis across layers (Qwen3-8B, group_size={gs})")
    ax.legend(fontsize=8, ncol=4, loc="upper center", framealpha=0.8)
    ax.set_xlim(-1, n_layers)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    out1 = os.path.join(args.output_dir, "fig1_kurtosis_vs_depth.png")
    fig.savefig(out1, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out1}")

    # ═══════ Figure 3: Weight distribution comparison ═══════
    print("Generating fig3_distribution_comparison.png ...")
    # Use a representative layer (middle layer)
    li_mid = n_layers // 2
    layer = layers[li_mid]

    attn_w = get_module(layer, "self_attn.q_proj").weight.data.float()
    mlp_w = get_module(layer, "mlp.down_proj").weight.data.float()

    attn_norm = group_normalize(attn_w, gs).reshape(-1).numpy()
    mlp_norm = group_normalize(mlp_w, gs).reshape(-1).numpy()

    # Subsample for speed
    rng = np.random.RandomState(0)
    attn_norm = attn_norm[rng.choice(len(attn_norm), min(100000, len(attn_norm)), replace=False)]
    mlp_norm = mlp_norm[rng.choice(len(mlp_norm), min(100000, len(mlp_norm)), replace=False)]

    # WSQ Lloyd-Max levels (normalized to [-1,1])
    wsq_levels = np.array([-1.0, -0.6962, -0.5251, -0.3949, -0.2844,
                           -0.1848, -0.0911, 0.0, 0.0796, 0.1609,
                           0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])
    # Uniform levels (4-bit: 16 levels, symmetric)
    uniform_levels = np.linspace(-1, 1, 16)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)

    for ax, w_norm, title, color in [
        (axes[0], attn_norm, f"Attention (q_proj, L{li_mid})", "#2196F3"),
        (axes[1], mlp_norm, f"MLP (down_proj, L{li_mid})", "#E53935"),
    ]:
        ax.hist(w_norm, bins=80, density=True, color=color, alpha=0.5, edgecolor="white", linewidth=0.3)
        # Overlay Gaussian
        x = np.linspace(-1, 1, 200)
        from scipy.stats import norm
        ax.plot(x, norm.pdf(x, 0, w_norm.std()), "k--", linewidth=1.5, alpha=0.7, label="Gaussian fit")
        # Uniform levels
        for lv in uniform_levels:
            ax.axvline(lv, color="#2196F3", linewidth=0.8, alpha=0.6, linestyle="-")
        # WSQ levels
        for lv in wsq_levels:
            ax.axvline(lv, color="#FF8F00", linewidth=1.2, alpha=0.8, linestyle="--")
        ax.set_xlabel("Normalized weight")
        ax.set_title(title)
        ax.set_xlim(-1.1, 1.1)
        ax.grid(True, alpha=0.2)

    axes[0].set_ylabel("Density")
    # Custom legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#2196F3", linewidth=1, label="Uniform levels"),
        Line2D([0], [0], color="#FF8F00", linewidth=1.2, linestyle="--", label="WSQ levels"),
        Line2D([0], [0], color="k", linewidth=1.5, linestyle="--", label="Gaussian fit"),
    ]
    axes[1].legend(handles=legend_elements, fontsize=8, loc="upper right")
    plt.tight_layout()
    out3 = os.path.join(args.output_dir, "fig3_distribution_comparison.png")
    fig.savefig(out3, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out3}")

    # ═══════ Figure 6: QQ plot ═══════
    print("Generating fig6_qq_plot.png ...")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    for ax, w_norm, title, color in [
        (axes[0], attn_norm, f"Attention (q_proj, L{li_mid})", "#2196F3"),
        (axes[1], mlp_norm, f"MLP (down_proj, L{li_mid})", "#E53935"),
    ]:
        # Subsample for QQ plot
        n_qq = min(5000, len(w_norm))
        w_sample = rng.choice(w_norm, n_qq, replace=False)
        sp_stats.probplot(w_sample, dist="norm", plot=ax)

        # Style
        ax.get_lines()[0].set_color(color)
        ax.get_lines()[0].set_markersize(2)
        ax.get_lines()[0].set_alpha(0.3)
        ax.get_lines()[1].set_color("k")
        ax.get_lines()[1].set_linewidth(1.5)

        ax.set_xlabel("Theoretical Quantiles")
        ax.set_ylabel("Ordered Values")
        ax.set_title(title)
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out6 = os.path.join(args.output_dir, "fig6_qq_plot.png")
    fig.savefig(out6, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {out6}")

    # Print summary
    print("\n=== Excess Kurtosis Summary ===")
    for mn_short in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
        vals = kurt_data[mn_short]
        means = [v[1] for v in vals]
        print(f"  {MODULES[mn_short]:>16s}: mean={np.mean(means):.2f}, min={np.min(means):.2f}, max={np.max(means):.2f}")


if __name__ == "__main__":
    main()
