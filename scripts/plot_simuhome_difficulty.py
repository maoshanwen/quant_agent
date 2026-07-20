#!/usr/bin/env python3
"""Figure 3 — SimuHome difficulty amplification effect (Paper B style).

Single-panel figure: absolute score by difficulty level (L1→L4) for each method.
Highlights how quantization degradation amplifies with task difficulty.

Data source: paper_draft_wsq.md §4.3 Table 2 SimuHome rows.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

# ── Paper B style settings ──
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 9,
    "figure.figsize": (8, 5.5),
})

# ── Data (from paper_draft_wsq.md Table 2) ──
# (label, [L1, L2, L3, L4], color, marker, linestyle, linewidth, alpha)
groups = {
    "4-bit": [
        ("FP16",           [0.75, 0.70, 0.05, 0.00], "#1f1f1f", "o", "-",  2.5, 1.0),
        ("AWQ@4",          [0.75, 0.85, 0.05, 0.00], "#4daf4e", "s", "--", 1.8, 0.85),
        ("PAROQUANT@4",    [0.85, 0.85, 0.10, 0.00], "#66c2a5", "P", "--", 1.8, 0.85),
        ("WSQ@4",          [0.75, 0.80, 0.10, 0.00], "#377eb8", "v", "--", 1.8, 0.85),
        ("OmniQuant@4",    [0.85, 0.40, 0.15, 0.00], "#984ea3", "D", "--", 1.8, 0.85),
        ("QuIP#@4 (pad)",  [0.80, 0.15, 0.10, 0.00], "#ff7f00", "^", "--", 1.8, 0.85),
    ],
    "3-bit": [
        ("OmniQuant@3",    [0.70, 0.40, 0.05, 0.00], "#984ea3", "D", ":",  1.8, 0.75),
        ("QuIP#@3 (pad)",  [0.60, 0.15, 0.00, 0.00], "#ff7f00", "^", ":",  1.8, 0.75),
    ],
    "2-bit": [
        ("OmniQuant@2",    [0.00, 0.00, 0.00, 0.00], "#984ea3", "D", "-.", 1.8, 0.65),
        ("QuIP#@2 (pad)",  [0.00, 0.00, 0.00, 0.00], "#ff7f00", "^", "-.", 1.8, 0.65),
    ],
}

levels = ["L1\n(basic)", "L2\n(multi-step)", "L3\n(complex)", "L4\n(extreme)"]
x = np.arange(len(levels))

fig, ax = plt.subplots(figsize=(8, 5.5))

# Shaded collapse zone
ax.axhspan(-0.02, 0.08, color="gray", alpha=0.08, zorder=0)
ax.text(3.15, 0.04, "collapse\nzone", fontsize=8, color="gray", va="center", ha="left")

for group_name, methods in groups.items():
    for label, scores, color, marker, ls, lw, alpha in methods:
        ms = 8
        ax.plot(x, scores, marker=marker, color=color, linestyle=ls,
                linewidth=lw, markersize=ms, alpha=alpha, label=label,
                zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(levels, fontsize=11)
ax.set_ylabel("SimuHome Score", fontsize=13)
ax.set_title("Difficulty Amplification: SimuHome Score by Complexity Level", fontsize=13)
ax.set_ylim(-0.05, 1.0)
ax.set_xlim(-0.3, 3.5)

# Legend: outside right, grouped
leg = ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5),
                framealpha=0.9, title="Methods", title_fontsize=10)

ax.grid(True, alpha=0.2, axis="y", linestyle="-")

# Annotate key insight
ax.annotate("L1→L2: quantized methods\ndrop faster than FP16",
            xy=(1, 0.35), xytext=(1.5, 0.60),
            fontsize=8.5, color="#555555",
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
            ha="center")

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "results",
                   "fig3_simuhome_difficulty.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=200, bbox_inches="tight")
print(f"Saved: {out}")

# Also save PDF version for paper
out_pdf = out.replace(".png", ".pdf")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved: {out_pdf}")
