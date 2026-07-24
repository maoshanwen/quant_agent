#!/usr/bin/env python3
"""引言图生成 — Jump Degradation Motivation Figure.

左面板: 正态分布 + 均匀量化级别 vs WSQ 非均匀级别
右面板: 逐层激活 MSE (Uniform vs WSQ)，标注跳变点

数据来源: paper_draft.md §5.1 D1 实验数据 (稀疏点插值)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ============================================================
# 颜色与全局样式
# ============================================================
# 学术配色：蓝-橙双色主调（Uniform=蓝，WSQ=橙），白底，serif 字体
C_UNIFORM = "#5B9BD5"   # 学术蓝（Uniform，浅蓝）
C_WSQ     = "#E6862E"   # 学术橙（WSQ）
C_RED     = "#9E3B33"   # 暗红（跳变标注）
C_ORANGE  = "#6B7280"   # 中性灰（次要标注）
C_GRAY    = "#6B7280"   # 中性灰
BG_GRAY   = "#FFFFFF"   # 纯白底

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
})

# ============================================================
# 面板 1: 正态分布 + 量化级别
# ============================================================
def plot_distribution_panel(ax):
    """画正态分布曲线 + 均匀/WSQ 量化级别."""
    x = np.linspace(-3.5, 3.5, 500)
    pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x**2)

    ax.plot(x, pdf, color="black", linewidth=1.8, zorder=5)
    ax.fill_between(x, pdf, alpha=0.08, color="black")

    # 均匀 16 级 (在 [-1, 1] 归一化空间, 映射到 ±3σ)
    uniform_levels = np.linspace(-1.0, 1.0, 16) * 3.0
    for lv in uniform_levels:
        idx = np.argmin(np.abs(x - lv))
        ax.axvline(lv, color=C_UNIFORM, alpha=0.35, linewidth=0.8, zorder=1)
        ax.plot(lv, pdf[idx], "v", color=C_UNIFORM, markersize=5, zorder=6)

    # WSQ Lloyd-Max 16 级 (非均匀, 中心密尾部疏)
    wsq_levels_raw = np.array([
        -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
         0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
    ])
    wsq_levels = wsq_levels_raw * 3.0  # 映射到 ±3σ
    for lv in wsq_levels:
        idx = np.argmin(np.abs(x - lv))
        ax.axvline(lv, color=C_WSQ, alpha=0.35, linewidth=0.8, linestyle="--", zorder=1)
        ax.plot(lv, pdf[idx], "^", color=C_WSQ, markersize=5, zorder=6)

    # 标注区域（降低阴影透明度，保持克制）
    # 中心精度不足
    ax.axvspan(-0.8, 0.8, alpha=0.06, color=C_RED, zorder=0)
    ax.annotate("Precision\ninsufficient", xy=(0, pdf[250] * 0.5),
                fontsize=8, color=C_RED, ha="center", va="center", style="italic")

    # 尾部码字浪费
    ax.axvspan(2.0, 3.2, alpha=0.06, color=C_ORANGE, zorder=0)
    ax.axvspan(-3.2, -2.0, alpha=0.06, color=C_ORANGE, zorder=0)
    ax.annotate("Wasted\ncodes", xy=(2.6, pdf[100] * 0.4),
                fontsize=8, color=C_ORANGE, ha="center", va="center", style="italic")

    # 图例
    ax.plot([], [], "v", color=C_UNIFORM, markersize=6, label="Uniform levels (16)")
    ax.plot([], [], "^", color=C_WSQ, markersize=6, label="WSQ levels (Lloyd-Max)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    ax.set_xlabel("Weight value $w$", fontsize=11)
    ax.set_ylabel("Density $p(w)$", fontsize=11)
    ax.set_title("(a) Level–distribution mismatch", fontsize=12, fontweight="bold")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(-0.02, 0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# 面板 2: 逐层激活 MSE
# ============================================================
def plot_layer_mse_panel(ax):
    """画逐层激活 MSE 曲线, 标注跳变点. 使用完整 40 层实验数据."""
    import json, os
    # 加载完整实验数据
    json_path = os.path.join(os.path.dirname(__file__), "..", "results", "jump_comparison_full.json")
    with open(json_path) as f:
        data = json.load(f)

    all_layers = np.arange(40)
    uniform_mse = np.array([data["uniform"]["layer_errors"][i]["activation_mse"] for i in range(40)])
    wsq_mse     = np.array([data["wsq"]["layer_errors"][i]["activation_mse"] for i in range(40)])

    ax.semilogy(all_layers, uniform_mse, color=C_UNIFORM, linewidth=2.0, marker="o",
                markersize=3, label="Uniform (RTN 4-bit)", zorder=5)
    ax.semilogy(all_layers, wsq_mse, color=C_WSQ, linewidth=2.0, marker="s",
                markersize=3, label="WSQ (Lloyd-Max 4-bit)", zorder=5)

    # 标注跳变点
    # L6 突发跳变
    ax.annotate("Sudden jump\n(L6)", xy=(6, uniform_mse[6]), xytext=(10, uniform_mse[6] * 3),
                fontsize=9, color=C_RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
                ha="center")

    # L33-39 级联跳变
    ax.annotate("Cascading\n(L33-39)", xy=(36, uniform_mse[36]), xytext=(28, uniform_mse[36] * 0.3),
                fontsize=9, color=C_RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
                ha="center")

    # WSQ 优势区域标注
    ax.fill_between(all_layers, wsq_mse, uniform_mse, alpha=0.06, color=C_WSQ, zorder=0)
    ax.annotate("WSQ reduces\nfinal MSE by 40.6%",
                xy=(39, (uniform_mse[39] * wsq_mse[39])**0.5),
                xytext=(22, 5e-01),
                fontsize=9, color=C_WSQ, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_WSQ, lw=1.2),
                ha="center")

    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_xlabel("Transformer layer", fontsize=11)
    ax.set_ylabel("Activation MSE (log scale)", fontsize=11)
    ax.set_title("(b) Jump degradation across layers", fontsize=12, fontweight="bold")
    ax.set_xlim(-1, 41)
    ax.set_ylim(1e-5, 1e2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============================================================
# 组装
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0))

plot_distribution_panel(ax1)
plot_layer_mse_panel(ax2)

fig.suptitle("Uniform quantization levels mismatch LLM weight distributions,\ncausing jump degradation",
             fontsize=13, fontweight="bold", y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.93])
# 加大两面板间距，避免中间箭头遮挡右图 y 轴
fig.subplots_adjust(wspace=0.30)

# 中间因果箭头：靠近左图一侧（间隙偏左 30% 处）
pos1 = ax1.get_position()
pos2 = ax2.get_position()
x_mid = pos1.x1 + (pos2.x0 - pos1.x1) * 0.30
fig.text(x_mid, 0.52, r"$\Rightarrow$", fontsize=18, ha="center", va="center",
         color=C_GRAY, fontweight="bold")
fig.text(x_mid, 0.45, "causes", fontsize=9, ha="center", va="center",
         color=C_GRAY, style="italic")

fig.savefig("docs/paper_wsq/figures/fig_intro_motivation.png", dpi=200, bbox_inches="tight",
            facecolor="white", edgecolor="none")
fig.savefig("docs/paper_wsq/figures/fig_intro_motivation.pdf", bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: results/fig_intro_motivation.png")
print("Saved: results/fig_intro_motivation.pdf")
plt.close()
