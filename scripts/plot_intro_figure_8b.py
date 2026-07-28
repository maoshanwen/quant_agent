#!/usr/bin/env python3
"""8B 版引言图生成 — Jump Degradation Motivation Figure (Qwen3-8B).

左面板: 正态分布 + 均匀量化级别 vs WSQ 非均匀级别（与14B版完全相同）
右面板: Qwen3-8B 逐层激活 MSE (Uniform vs WSQ)，标注跳变点

数据来源: results/jump_comparison_8b.json
样式: 与 plot_intro_figure.py 完全一致
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json, os

# ============================================================
# 颜色与全局样式（与14B版完全一致）
# ============================================================
C_UNIFORM = "#5B9BD5"
C_WSQ     = "#E6862E"
C_RED     = "#9E3B33"
C_ORANGE  = "#6B7280"
C_GRAY    = "#6B7280"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 19,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
})

NUM_LAYERS = 36

# ============================================================
# 面板 1: 正态分布 + 量化级别（与14B版完全相同）
# ============================================================
def plot_distribution_panel(ax):
    x = np.linspace(-3.5, 3.5, 500)
    pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x**2)

    ax.plot(x, pdf, color="black", linewidth=1.8, zorder=5)
    ax.fill_between(x, pdf, alpha=0.08, color="black")

    uniform_levels = np.linspace(-1.0, 1.0, 16) * 3.0
    for lv in uniform_levels:
        idx = np.argmin(np.abs(x - lv))
        ax.axvline(lv, color=C_UNIFORM, alpha=0.35, linewidth=0.8, zorder=1)
        ax.plot(lv, pdf[idx], "v", color=C_UNIFORM, markersize=5, zorder=6)

    wsq_levels_raw = np.array([
        -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
         0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
    ])
    wsq_levels = wsq_levels_raw * 3.0
    for lv in wsq_levels:
        idx = np.argmin(np.abs(x - lv))
        ax.axvline(lv, color=C_WSQ, alpha=0.35, linewidth=0.8, linestyle="--", zorder=1)
        ax.plot(lv, pdf[idx], "^", color=C_WSQ, markersize=5, zorder=6)

    ax.axvspan(-0.8, 0.8, alpha=0.06, color=C_RED, zorder=0)
    ax.annotate("Precision\ninsufficient", xy=(0, pdf[250] * 0.5),
                fontsize=16, color=C_RED, ha="center", va="center", style="italic")

    ax.axvspan(2.0, 3.2, alpha=0.06, color=C_ORANGE, zorder=0)
    ax.axvspan(-3.2, -2.0, alpha=0.06, color=C_ORANGE, zorder=0)
    ax.annotate("Wasted\ncodes", xy=(2.6, pdf[100] * 0.4),
                fontsize=16, color=C_ORANGE, ha="center", va="center", style="italic")

    ax.plot([], [], "v", color=C_UNIFORM, markersize=6, label="Uniform levels (16)")
    ax.plot([], [], "^", color=C_WSQ, markersize=6, label="WSQ levels (Lloyd-Max)")
    ax.legend(loc="upper left", fontsize=11, framealpha=0.9)

    ax.set_xlabel("Weight value $w$", fontsize=19)
    ax.set_ylabel("Density $p(w)$", fontsize=19)
    ax.set_title("(a) Level-distribution mismatch", fontsize=20, fontweight="bold")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-0.02, 0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# 面板 2: 逐层激活 MSE (Qwen3-8B)
# ============================================================
def plot_layer_mse_panel(ax):
    json_path = os.path.join(os.path.dirname(__file__), "..", "results", "jump_comparison_8b.json")
    with open(json_path) as f:
        data = json.load(f)

    all_layers = np.arange(NUM_LAYERS)
    uniform_mse = np.array([data["uniform"]["layer_errors"][i]["activation_mse"] for i in range(NUM_LAYERS)])
    wsq_mse     = np.array([data["wsq"]["layer_errors"][i]["activation_mse"] for i in range(NUM_LAYERS)])

    ax.semilogy(all_layers, uniform_mse, color=C_UNIFORM, linewidth=2.0, marker="o",
                markersize=3, label="Uniform (RTN 4-bit)", zorder=5)
    ax.semilogy(all_layers, wsq_mse, color=C_WSQ, linewidth=2.0, marker="s",
                markersize=3, label="WSQ (Lloyd-Max 4-bit)", zorder=5)

    # 标注跳变点 — 8B 版
    # L16 突发跳变（Uniform 专属，WSQ 已消除）
    ax.annotate("Sudden jump\n(L16, Uniform only)",
                xy=(16, uniform_mse[16]), xytext=(8, 5e-1),
                fontsize=17, color=C_RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
                ha="center")

    # L31-33 级联跳变
    ax.annotate("Cascading\n(L31-33)",
                xy=(32, uniform_mse[32]), xytext=(24, uniform_mse[32] * 0.3),
                fontsize=17, color=C_RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
                ha="center")

    # WSQ 优势区域标注
    ax.fill_between(all_layers, wsq_mse, uniform_mse, alpha=0.06, color=C_WSQ, zorder=0)
    ax.annotate("WSQ eliminates\nL16 jump entirely",
                xy=(16, wsq_mse[16]),
                xytext=(22, 8e-4),
                fontsize=17, color=C_WSQ, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_WSQ, lw=1.2),
                ha="center")

    ax.legend(loc="upper left", fontsize=15, framealpha=0.9)
    ax.set_xlabel("Transformer layer", fontsize=19)
    ax.set_ylabel("Activation MSE (log scale)", fontsize=19)
    ax.set_title("(b) Jump degradation across layers (Qwen3-8B)", fontsize=20, fontweight="bold")
    ax.set_xlim(-1, NUM_LAYERS)
    ax.set_ylim(1e-5, 1e3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# 组装
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))

plot_distribution_panel(ax1)
plot_layer_mse_panel(ax2)

plt.tight_layout()
fig.subplots_adjust(wspace=0.30)

# 中间因果箭头
pos1 = ax1.get_position()
pos2 = ax2.get_position()
x_mid = pos1.x1 + (pos2.x0 - pos1.x1) * 0.30
fig.text(x_mid, 0.55, r"$\Rightarrow$", fontsize=28, ha="center", va="center",
         color=C_GRAY, fontweight="bold")
fig.text(x_mid, 0.47, "causes", fontsize=15, ha="center", va="center",
         color=C_GRAY, style="italic")

fig.savefig("docs/paper_wsq/figures/fig_intro_motivation_8b.png", dpi=200, bbox_inches="tight",
            facecolor="white", edgecolor="none")
fig.savefig("docs/paper_wsq/figures/fig_intro_motivation_8b.pdf", bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: docs/paper_wsq/figures/fig_intro_motivation_8b.png")
print("Saved: docs/paper_wsq/figures/fig_intro_motivation_8b.pdf")
plt.close()
