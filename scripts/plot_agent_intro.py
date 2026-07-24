#!/usr/bin/env python3
"""Quant-Agent 引言图 — 传统范式 vs Agent 自适应范式.

左面板: 传统一次性量化 → 质量不可逆衰减
右面板: Agent 闭环 → 部署→观测→适应→重新量化 → 质量持续提升
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc
from matplotlib.lines import Line2D

# ============================================================
# 颜色与全局样式
# ============================================================
# 学术克制配色: 低饱和、冷暖对比、白底
C_FP16    = "#455A64"   # 蓝灰 - FP16
C_QUANT   = "#8B3A3A"   # 暗砖红 - 量化/损伤 (传统侧强调)
C_DEPLOY  = "#546E7A"   # 石板灰 - 部署
C_MONITOR = "#B26A00"   # 琥珀 - 监控
C_ADAPT   = "#1A3A6B"   # 深靛蓝 - 适应 (Agent侧强调)
C_REQUANT = "#2C5F5D"   # 青墨 - 重新量化
C_GRAY    = "#78909C"
C_BG_LEFT = "#FFFFFF"   # 纯白底 (传统侧)
C_BG_RIGHT = "#FFFFFF"  # 纯白底 (Agent侧)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.linewidth": 1.2,
})


def draw_rounded_box(ax, xy, width, height, text, color, fontsize=9,
                     text_color="white", alpha=0.95, radius=0.02):
    """绘制圆角矩形框."""
    x, y = xy
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle=f"round,pad=0,rounding_size={radius}",
                         facecolor=color, edgecolor="white",
                         linewidth=1.5, alpha=alpha, zorder=3)
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text,
            ha="center", va="center", fontsize=fontsize,
            color=text_color, fontweight="bold", zorder=4)


def draw_arrow(ax, start, end, color=C_GRAY, lw=1.8, style="->"):
    """绘制箭头."""
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw),
                zorder=2)


# ============================================================
# 创建画布
# ============================================================
fig = plt.figure(figsize=(15, 7.5))

# ============================================================
# 左面板: 传统一次性量化范式
# ============================================================
ax_left = fig.add_axes([0.03, 0.08, 0.44, 0.82])
ax_left.set_xlim(0, 10)
ax_left.set_ylim(0, 10)
ax_left.axis("off")
ax_left.set_facecolor(C_BG_LEFT)

# 标题
ax_left.text(5, 9.5, "Traditional Paradigm", ha="center", va="top",
             fontsize=14, fontweight="bold", color=C_QUANT)
ax_left.text(5, 8.9, "One-time compression, permanent loss",
             ha="center", va="top", fontsize=10, color=C_GRAY, style="italic")

# 流程框 - 线性流水线
box_w, box_h = 2.0, 0.9
y_flow = 6.8

# FP16 Model
draw_rounded_box(ax_left, (0.3, y_flow), box_w, box_h,
                 "FP16 Model", C_FP16, fontsize=10)
# 箭头
draw_arrow(ax_left, (2.4, y_flow + box_h/2), (3.0, y_flow + box_h/2), color=C_GRAY)
# Quantize
draw_rounded_box(ax_left, (3.0, y_flow), box_w, box_h,
                 "Quantize", C_QUANT, fontsize=10)
# 箭头
draw_arrow(ax_left, (5.1, y_flow + box_h/2), (5.7, y_flow + box_h/2), color=C_GRAY)
# Static N-bit
draw_rounded_box(ax_left, (5.7, y_flow), box_w, box_h,
                 "Static N-bit", C_GRAY, fontsize=10)
# 箭头
draw_arrow(ax_left, (7.8, y_flow + box_h/2), (8.2, y_flow + box_h/2), color=C_GRAY)
# Deploy
draw_rounded_box(ax_left, (8.2, y_flow), 1.5, box_h,
                 "Deploy", C_DEPLOY, fontsize=9)

# 不可逆标记 - 大叉号
ax_left.plot([4.0, 4.6], [6.3, 5.7], color=C_QUANT, lw=3, zorder=5)
ax_left.plot([4.6, 4.0], [6.3, 5.7], color=C_QUANT, lw=3, zorder=5)
ax_left.text(4.3, 5.4, "Irreversible", ha="center", fontsize=8,
             color=C_QUANT, style="italic", fontweight="bold")

# 质量衰减曲线
ax_quality = ax_left.inset_axes([0.5, 0.08, 0.85, 0.38])
t = np.linspace(0, 10, 100)
quality = 0.9 * np.exp(-0.25 * t) + 0.05
ax_quality.plot(t, quality, color=C_QUANT, linewidth=2.5, zorder=5)
ax_quality.fill_between(t, quality, alpha=0.1, color=C_QUANT)

# 标注衰减
ax_quality.annotate("Quality\ndegrades", xy=(5, quality[50]),
                    xytext=(7, 0.5), fontsize=9, color=C_QUANT,
                    fontweight="bold", ha="center",
                    arrowprops=dict(arrowstyle="->", color=C_QUANT, lw=1.5))

ax_quality.set_xlim(0, 10)
ax_quality.set_ylim(0, 1.05)
ax_quality.set_xlabel("Deployment time", fontsize=9)
ax_quality.set_ylabel("Task quality", fontsize=9)
ax_quality.set_title("Quality trajectory", fontsize=10, fontweight="bold", pad=5)
ax_quality.spines["top"].set_visible(False)
ax_quality.spines["right"].set_visible(False)
ax_quality.tick_params(labelsize=8)

# 底部标注
ax_left.text(5, 0.02, "Fixed quantization cannot adapt to\ntask-specific demands",
             ha="center", va="bottom", fontsize=9, color=C_GRAY, style="italic",
             transform=ax_left.transAxes)


# ============================================================
# 右面板: Agent 自适应范式
# ============================================================
ax_right = fig.add_axes([0.53, 0.08, 0.44, 0.82])
ax_right.set_xlim(0, 10)
ax_right.set_ylim(0, 10)
ax_right.axis("off")
ax_right.set_facecolor(C_BG_RIGHT)

# 标题
ax_right.text(5, 9.5, "Quant-Agent Paradigm", ha="center", va="top",
              fontsize=14, fontweight="bold", color=C_ADAPT)
ax_right.text(5, 8.9, "Quantization as starting point, continuous improvement",
              ha="center", va="top", fontsize=10, color=C_GRAY, style="italic")

# 环形流程 - 6个节点围成圆环
cx, cy = 5.0, 5.2
radius = 2.8
n_nodes = 6
angles = np.linspace(np.pi/2, np.pi/2 - 2*np.pi, n_nodes, endpoint=False)

nodes = [
    ("Quantize", C_QUANT),
    ("Deploy", C_DEPLOY),
    ("Monitor", C_MONITOR),
    ("Detect\ngaps", C_MONITOR),
    ("Adapt", C_ADAPT),
    ("Re-quantize", C_REQUANT),
]

node_positions = []
box_size = 1.4
for i, (label, color) in enumerate(nodes):
    angle = angles[i]
    nx = cx + radius * np.cos(angle)
    ny = cy + radius * np.sin(angle)
    node_positions.append((nx, ny))
    draw_rounded_box(ax_right, (nx - box_size/2, ny - 0.45),
                     box_size, 0.9, label, color, fontsize=8.5)

# 环形箭头（节点之间）
for i in range(n_nodes):
    j = (i + 1) % n_nodes
    x1, y1 = node_positions[i]
    x2, y2 = node_positions[j]
    # 计算箭头起止点（从框边缘出发）
    dx, dy = x2 - x1, y2 - y1
    dist = np.sqrt(dx**2 + dy**2)
    ux, uy = dx/dist, dy/dist
    start = (x1 + ux * 0.75, y1 + uy * 0.75)
    end = (x2 - ux * 0.75, y2 - uy * 0.75)
    # 颜色渐变
    color = nodes[j][1]
    draw_arrow(ax_right, start, end, color=color, lw=2.0)

# 中心标注
ax_right.text(cx, cy + 0.3, "Quant-Agent", ha="center", va="center",
              fontsize=13, fontweight="bold", color=C_ADAPT)
ax_right.text(cx, cy - 0.3, "autonomous\nloop", ha="center", va="center",
              fontsize=9, color=C_ADAPT, style="italic")

# 质量提升曲线
ax_quality_r = ax_right.inset_axes([0.5, 0.08, 0.85, 0.38])
t_r = np.linspace(0, 10, 100)
# 阶梯式上升 - 每次适应后质量跳升
quality_r = 0.4 + 0.05 * t_r + 0.12 * np.floor(t_r / 2.5)
quality_r = np.minimum(quality_r, 1.02)
# 添加锯齿效果使曲线更自然
quality_r += 0.015 * np.sin(4 * t_r)
quality_r = np.clip(quality_r, 0, 1.05)

ax_quality_r.plot(t_r, quality_r, color=C_ADAPT, linewidth=2.5, zorder=5)
ax_quality_r.fill_between(t_r, quality_r, alpha=0.1, color=C_ADAPT)

# 标注提升
for jump_t in [2.5, 5.0, 7.5]:
    idx = int(jump_t / 10 * 100)
    ax_quality_r.axvline(jump_t, color=C_ADAPT, alpha=0.3, linestyle="--", lw=1)

ax_quality_r.annotate("Quality\nimproves", xy=(5, quality_r[50]),
                      xytext=(7.5, 0.4), fontsize=9, color=C_ADAPT,
                      fontweight="bold", ha="center",
                      arrowprops=dict(arrowstyle="->", color=C_ADAPT, lw=1.5))

ax_quality_r.set_xlim(0, 10)
ax_quality_r.set_ylim(0, 1.15)
ax_quality_r.set_xlabel("Deployment time", fontsize=9)
ax_quality_r.set_ylabel("Task quality", fontsize=9)
ax_quality_r.set_title("Quality trajectory", fontsize=10, fontweight="bold", pad=5)
ax_quality_r.spines["top"].set_visible(False)
ax_quality_r.spines["right"].set_visible(False)
ax_quality_r.tick_params(labelsize=8)

# 底部标注
ax_right.text(5, 0.02, "Model gets better through use",
              ha="center", va="bottom", fontsize=9, color=C_ADAPT, style="italic",
              transform=ax_right.transAxes)


# ============================================================
# 中间分隔线
# ============================================================
fig.add_artist(plt.Line2D([0.50, 0.50], [0.05, 0.95],
                          transform=fig.transFigure, color="#E0E0E0",
                          linewidth=1.5, linestyle="--", zorder=1))

# 保存
plt.savefig("results/fig_agent_intro.png", dpi=200, bbox_inches="tight",
            facecolor="white", edgecolor="none")
plt.savefig("results/fig_agent_intro.pdf", bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: results/fig_agent_intro.png")
print("Saved: results/fig_agent_intro.pdf")
plt.close()
