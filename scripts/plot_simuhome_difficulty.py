#!/usr/bin/env python3
"""Figure 3 — SimuHome difficulty amplification effect (Paper B style).

Single-panel figure: absolute score by difficulty level (L1→L4) for each method.
Highlights how quantization degradation amplifies with task difficulty.

Data source: paper_agent.tex Table 1 (tab:edge) SimuHome columns (SH-L1..L4).
Setup: FP16 baseline is QAT-adapted on edge data; all PTQ methods calibrated
on the same edge data for a fair comparison.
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

# ── Data (from paper_agent.tex Table 1, SimuHome SH-L1..L4 columns) ──
# (label, [L1, L2, L3, L4], color, marker, linestyle, linewidth, alpha)
groups = {
    "4-bit": [
        ("FP16 (edge-QAT)", [0.85, 0.70, 0.15, 0.05], "#1f1f1f", "o", "-",  2.5, 1.0),
        ("AWQ@4",           [0.75, 0.65, 0.05, 0.00], "#4daf4e", "s", "--", 1.8, 0.85),
        ("PAROQUANT@4",     [0.85, 0.65, 0.10, 0.00], "#66c2a5", "P", "--", 1.8, 0.85),
        ("OmniQuant@4",     [0.85, 0.40, 0.15, 0.00], "#984ea3", "D", "--", 1.8, 0.85),
        ("QuIP#@4",         [0.80, 0.15, 0.10, 0.00], "#ff7f00", "^", "--", 1.8, 0.85),
        ("Q-agent@4",       [0.85, 0.75, 0.20, 0.05], "#e41a1c", "*", "-",  2.2, 1.0),
    ],
    "3-bit": [
        ("OmniQuant@3",     [0.70, 0.30, 0.05, 0.00], "#984ea3", "D", ":",  1.8, 0.75),
        ("QuIP#@3",         [0.60, 0.15, 0.00, 0.00], "#ff7f00", "^", ":",  1.8, 0.75),
        ("Q-agent@3",       [0.85, 0.35, 0.10, 0.05], "#e41a1c", "*", ":",  2.2, 0.95),
    ],
    "2-bit": [
        ("OmniQuant@2",     [0.00, 0.00, 0.00, 0.00], "#984ea3", "D", "-.", 1.8, 0.65),
        ("QuIP#@2",         [0.00, 0.00, 0.00, 0.00], "#ff7f00", "^", "-.", 1.8, 0.65),
        ("Q-agent@2",       [0.65, 0.25, 0.05, 0.00], "#e41a1c", "*", "-.", 2.2, 0.95),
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
        ms = 11 if marker == "*" else 8
        ax.plot(x, scores, marker=marker, color=color, linestyle=ls,
                linewidth=lw, markersize=ms, alpha=alpha, label=label,
                zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(levels, fontsize=11)
ax.set_ylabel("SimuHome Score", fontsize=13)
ax.set_ylim(-0.05, 1.0)
ax.set_xlim(-0.3, 3.5)

# Legend: outside right, grouped
leg = ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5),
                framealpha=0.9, title="Methods", title_fontsize=10)

ax.grid(True, alpha=0.2, axis="y", linestyle="-")

# Annotate key insight
ax.annotate("L1→L2: most quantized methods\ndrop faster than FP16",
            xy=(1.1, 0.42), xytext=(2.15, 0.78),
            fontsize=8.5, color="#555555",
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
            ha="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))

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
