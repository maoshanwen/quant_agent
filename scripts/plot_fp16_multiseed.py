#!/usr/bin/env python3
"""生成 FP16 vs 量化对比图 + 多 seed 误差棒图.

输出:
    results/figures/fig6_fp16_vs_quant.png
    results/figures/fig7_multiseed_simuhome.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_latest_detail(input_dir: str, task: str) -> dict:
    """Load the latest detail file for a task."""
    p = Path(input_dir)
    files = sorted(p.glob(f"detail_{task}_*.json"))
    if not files:
        raise FileNotFoundError(f"No detail for {task} in {input_dir}")
    with open(files[-1]) as f:
        return json.load(f)


def load_multiseed(input_dir: str, task: str = "SimuHome") -> dict:
    """Load multi-seed results."""
    p = Path(input_dir)
    files = sorted(p.glob(f"multiseed_{task}_*.json"))
    if not files:
        raise FileNotFoundError(f"No multiseed data in {input_dir}")
    with open(files[-1]) as f:
        return json.load(f)


# ============================================================
# Figure 6: FP16 vs 2-bit Quantized adaptation curves
# ============================================================
def plot_fp16_vs_quant():
    tasks = ["SimuHome", "ChinaTravel", "MatPlotAgent"]
    task_labels = {
        "SimuHome": "SimuHome",
        "ChinaTravel": "ChinaTravel",
        "MatPlotAgent": "MatPlotAgent",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    for idx, task in enumerate(tasks):
        ax = axes[idx]

        # Load quantized (2-bit) and FP16 data
        quant_data = load_latest_detail("results/online_adapt", task)
        fp16_data = load_latest_detail("results/online_adapt_fp16", task)

        # Use "learned" strategy for both
        quant_rounds = quant_data["learned"]
        fp16_rounds = fp16_data["learned"]

        quant_scores = [r["post_score"] for r in quant_rounds]
        fp16_scores = [r["post_score"] for r in fp16_rounds]

        rounds = list(range(1, len(quant_scores) + 1))

        # Plot curves
        ax.plot(rounds, quant_scores, "o-", color="#e74c3c", linewidth=2,
                markersize=5, label="2-bit Quantized + Adapt")
        ax.plot(rounds, fp16_scores, "s--", color="#3498db", linewidth=2,
                markersize=5, label="FP16 + Adapt")

        # Fill the gap
        ax.fill_between(rounds, quant_scores, fp16_scores,
                        alpha=0.12, color="#2ecc71",
                        label="Adaptation gap")

        # Annotate improvements
        quant_delta = quant_scores[-1] - quant_scores[0]
        fp16_delta = fp16_scores[-1] - fp16_scores[0]

        ax.set_title(task_labels[task])
        ax.set_xlabel("Adaptation Round")
        if idx == 0:
            ax.set_ylabel("Task Score")
        ax.set_ylim(-0.02, 1.0)
        ax.set_xticks([1, 5, 10, 15])

        # Text annotation
        ax.text(0.97, 0.03,
                f"2-bit: Δ={quant_delta:+.3f}\nFP16: Δ={fp16_delta:+.3f}",
                transform=ax.transAxes, fontsize=8,
                verticalalignment="bottom", horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))

        if idx == 0:
            ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    out_path = "results/figures/fig6_fp16_vs_quant.png"
    plt.savefig(out_path)
    plt.savefig(out_path.replace(".png", ".pdf"))
    print(f"Saved: {out_path}")
    plt.close()


# ============================================================
# Figure 7: Multi-seed SimuHome with error bars
# ============================================================
def plot_multiseed():
    data = load_multiseed("results/online_adapt_multiseed", "SimuHome")
    stats = data["stats"]

    strategies = ["learned", "fixed", "periodic", "random"]
    colors = {
        "learned": "#2ecc71",
        "fixed": "#3498db",
        "periodic": "#95a5a6",
        "random": "#e74c3c",
    }
    labels = {
        "learned": "Learned (ours)",
        "fixed": "Fixed threshold",
        "periodic": "Periodic",
        "random": "Random",
    }
    linestyles = {
        "learned": "-",
        "fixed": "--",
        "periodic": "-.",
        "random": ":",
    }

    fig, ax = plt.subplots(figsize=(7, 4.5))

    rounds = list(range(1, 16))

    for strategy in strategies:
        s = stats[strategy]
        mean = np.array(s["per_round_mean"])
        ci95 = np.array(s["per_round_ci95"])

        ax.plot(rounds, mean, marker="o", linestyle=linestyles[strategy],
                color=colors[strategy], linewidth=2, markersize=5,
                label=labels[strategy])
        ax.fill_between(rounds, mean - ci95, mean + ci95,
                        alpha=0.15, color=colors[strategy])

    ax.set_xlabel("Adaptation Round")
    ax.set_ylabel("SimuHome Score (mean ± 95% CI)")
    ax.set_title("Multi-Seed Online Adaptation (n=5)")
    ax.set_ylim(-0.02, 0.55)
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    ax.legend(loc="lower right")

    # Add summary text
    text_lines = []
    for strategy in strategies:
        s = stats[strategy]
        text_lines.append(
            f"{labels[strategy]}: {s['final_score']['mean']:.3f}±{s['final_score']['std']:.3f}"
        )
    ax.text(0.03, 0.97, "\n".join(text_lines),
            transform=ax.transAxes, fontsize=8,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))

    plt.tight_layout()
    out_path = "results/figures/fig7_multiseed_simuhome.png"
    plt.savefig(out_path)
    plt.savefig(out_path.replace(".png", ".pdf"))
    print(f"Saved: {out_path}")
    plt.close()


if __name__ == "__main__":
    plot_fp16_vs_quant()
    plot_multiseed()
    print("Done!")
