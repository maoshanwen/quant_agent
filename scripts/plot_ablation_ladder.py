#!/usr/bin/env python3
"""WSQ 消融阶梯图 — 论文附录 Figure.

展示单一扭曲空间算子的维度逐级激活效果:
Scalar WSQ2 → +几何扭曲 → +格点(d=4) → +端到端精修(d=4) → +端到端精修(d=8)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# 消融数据
stages = ["Scalar WSQ2", "+ Geom. warp", "+ Lattice ($d$=4)", "+ Refine ($d$=4)", "+ Refine ($d$=8)"]
ppl_values = [676159, 39049, 52.16, 9.630, 8.970]
fp16_ppl = 8.128

# 颜色: 从红(不可用)到绿(接近FP16)
colors = ["#c0392b", "#e67e22", "#f39c12", "#27ae60", "#2ecc71"]

fig, ax = plt.subplots(figsize=(8, 5))

# 柱状图
x = np.arange(len(stages))
bars = ax.bar(x, ppl_values, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)

# FP16 基线
ax.axhline(y=fp16_ppl, color="black", linestyle="--", linewidth=1.5, label=f"FP16 baseline (PPL={fp16_ppl})")

# 标注数值
for i, (bar, ppl) in enumerate(zip(bars, ppl_values)):
    if ppl > 1000:
        # 大数值用科学计数法
        label = f"{ppl:.0f}"
        if ppl > 100000:
            label = f"{ppl/1000:.0f}K"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 0.7,
                label, ha="center", va="bottom", fontsize=9, fontweight="bold", color="white")
    else:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.02,
                f"{ppl:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

# 标注关键机制
mechanisms = [
    "collapse",
    "Geometric warp\nenforces normality",
    "High-dim lattice\nbreaks scalar limit",
    "End-to-end refinement\ncompensates residual",
    "Near FP16"
]
for i, mech in enumerate(mechanisms):
    if i > 0:
        ax.annotate(mech, xy=(i, ppl_values[i]), xytext=(i, ppl_values[i] * 3),
                    fontsize=7, ha="center", color="#555555",
                    arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8))

# 设置
ax.set_xticks(x)
ax.set_xticklabels(stages, rotation=15, ha="right")
ax.set_ylabel("WikiText-2 Perplexity (log scale)")
ax.set_title("WSQ 2-bit Ablation: Activating Dimensions of One Operator")
ax.set_yscale("log")
ax.legend(loc="upper right")
ax.grid(True, alpha=0.3, axis="y")
ax.set_ylim(1, 2e6)

# 添加可用区域标注
ax.axhspan(1, 20, alpha=0.1, color="green")
ax.text(4.5, 12, "Usable\nzone", fontsize=8, color="green", ha="center", va="center", alpha=0.6)

plt.tight_layout()

output_dir = Path(__file__).resolve().parent.parent / "results" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "fig4_ablation_ladder.png"
plt.savefig(output_path, dpi=300)
plt.savefig(output_path.with_suffix(".pdf"))
print(f"Saved: {output_path}")
plt.close()
