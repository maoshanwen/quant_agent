#!/usr/bin/env python3
"""跨模型 SimuHome 分层难度对比图 — 论文 Figure 4.

展示"任务难度放大量化损伤"跨架构、跨方法一致成立.
四条线: Qwen3-14B FP16, Llama 3.1 8B FP16 / AWQ / Full-stack QAT.
数据来源: 论文 Table 3.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# 论文 Table 3 数据
DIFFICULTIES = ["L1", "L2", "L3", "L4"]
SERIES = [
    {
        "name": "Qwen3-14B (FP16)",
        "scores": [0.750, 0.700, 0.050, 0.000],
        "color": "#2c3e50", "marker": "o", "ls": "-",
    },
    {
        "name": "Llama 3.1 8B (FP16)",
        "scores": [0.867, 0.033, 0.067, 0.000],
        "color": "#e74c3c", "marker": "s", "ls": "-",
    },
    {
        "name": "Llama 3.1 8B (AWQ W4G128)",
        "scores": [0.900, 0.067, 0.167, 0.000],
        "color": "#3498db", "marker": "^", "ls": "--",
    },
    {
        "name": "Llama 3.1 8B (Full-stack QAT @2)",
        "scores": [0.933, 0.000, 0.133, 0.000],
        "color": "#27ae60", "marker": "D", "ls": "-.",
    },
]


def plot_cross_model_difficulty(output_dir: str) -> None:
    """绘制跨模型难度放大折线图."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(len(DIFFICULTIES))

    for s in SERIES:
        ax.plot(
            x, s["scores"],
            marker=s["marker"], markersize=7, linewidth=2,
            color=s["color"], linestyle=s["ls"], label=s["name"],
        )

    # 坍塌区阴影
    ax.axhspan(0, 0.1, alpha=0.12, color="red")
    ax.text(3.35, 0.05, "Collapse\nzone", fontsize=9, color="red",
            ha="center", va="center", alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(DIFFICULTIES)
    ax.set_xlabel("Difficulty Level")
    ax.set_ylabel("SimuHome Score")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    output_path = Path(output_dir) / "fig6_cross_model_difficulty.png"
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.with_suffix(".pdf"))
    print(f"Saved: {output_path}")
    plt.close()


def main():
    output_dir = "results/figures"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plot_cross_model_difficulty(output_dir)


if __name__ == "__main__":
    main()
