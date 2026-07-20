#!/usr/bin/env python3
"""可视化 Agent 在线适应实验结果.

生成论文图表:
1. 在线适应曲线: score 随 episode 变化 (4种策略对比)
2. 触发效率对比柱状图
3. 分难度适应热力图

用法:
    python scripts/plot_online_adapt.py [--input-dir results/online_adapt] [--output-dir results/figures]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 论文风格设置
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

# 策略配色
STRATEGY_COLORS = {
    "learned": "#2ecc71",   # 绿色 (ours)
    "fixed": "#3498db",     # 蓝色
    "periodic": "#95a5a6",  # 灰色
    "random": "#e74c3c",    # 红色
}

STRATEGY_LABELS = {
    "learned": "Learned (ours)",
    "fixed": "Fixed threshold",
    "periodic": "Periodic",
    "random": "Random",
}

STRATEGY_LINESTYLES = {
    "learned": "-",
    "fixed": "--",
    "periodic": "-.",
    "random": ":",
}


def load_latest_data(input_dir: str) -> dict:
    """加载最新的实验数据."""
    input_path = Path(input_dir)
    
    # 找最新的 detail 文件
    detail_files = sorted(input_path.glob("detail_*.json"))
    if not detail_files:
        raise FileNotFoundError(f"No detail files found in {input_dir}")
    
    # 按任务分组，取最新的
    tasks = {}
    for f in detail_files:
        task_name = f.stem.split("_")[1]  # detail_SimuHome_20260720_...
        if task_name not in tasks or f > tasks[task_name]:
            tasks[task_name] = f
    
    data = {}
    for task_name, f in tasks.items():
        with open(f) as fp:
            data[task_name] = json.load(fp)
    
    return data


def plot_adaptation_curves(data: dict, output_dir: str) -> None:
    """绘制在线适应曲线 (Figure 5 左面板)."""
    tasks = list(data.keys())
    n_tasks = len(tasks)
    
    fig, axes = plt.subplots(1, n_tasks, figsize=(4.5 * n_tasks, 3.5), sharey=False)
    if n_tasks == 1:
        axes = [axes]
    
    for ax, task_name in zip(axes, tasks):
        task_data = data[task_name]
        strategies = list(task_data.keys())
        
        for strategy in ["learned", "fixed", "periodic", "random"]:
            if strategy not in task_data:
                continue
            
            rounds = task_data[strategy]
            episodes = []
            scores = []
            cum_episodes = 0
            
            for r in rounds:
                cum_episodes += r["episodes_this_round"]
                episodes.append(cum_episodes)
                scores.append(r["post_score"])
            
            ax.plot(
                episodes, scores,
                color=STRATEGY_COLORS[strategy],
                linestyle=STRATEGY_LINESTYLES[strategy],
                linewidth=2 if strategy == "learned" else 1.5,
                label=STRATEGY_LABELS[strategy],
                marker="o" if strategy == "learned" else None,
                markersize=4,
            )
            
            # 标注 learned 的触发点
            if strategy == "learned":
                for i, r in enumerate(rounds):
                    if r["triggered"]:
                        ax.axvline(
                            x=episodes[i], color=STRATEGY_COLORS["learned"],
                            alpha=0.2, linewidth=1, linestyle="--"
                        )
        
        ax.set_xlabel("Task Episodes")
        ax.set_ylabel("Task Score")
        ax.set_title(task_name)
        ax.legend(loc="lower right", framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, max(episodes) * 1.05)
        
        # 标注初始 score
        initial_score = task_data["learned"][0]["pre_score"]
        ax.axhline(y=initial_score, color="black", linestyle=":", alpha=0.3, linewidth=1)
        ax.annotate(
            f"Initial: {initial_score:.2f}",
            xy=(0, initial_score),
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=8,
            color="gray",
        )
    
    plt.tight_layout()
    output_path = Path(output_dir) / "fig5_online_adapt_curves.png"
    plt.savefig(output_path)
    plt.savefig(output_path.with_suffix(".pdf"))
    print(f"Saved: {output_path}")
    plt.close()


def plot_trigger_efficiency(data: dict, output_dir: str) -> None:
    """绘制触发效率对比柱状图 (Figure 5 右面板)."""
    tasks = list(data.keys())
    strategies = ["learned", "fixed", "periodic", "random"]
    
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    
    # 左图: 最终 score 对比
    ax = axes[0]
    x = np.arange(len(tasks))
    width = 0.2
    
    for i, strategy in enumerate(strategies):
        scores = []
        for task in tasks:
            if strategy in data[task]:
                final_score = data[task][strategy][-1]["post_score"]
            else:
                final_score = 0
            scores.append(final_score)
        
        bars = ax.bar(
            x + i * width, scores, width,
            label=STRATEGY_LABELS[strategy],
            color=STRATEGY_COLORS[strategy],
            alpha=0.8,
        )
    
    ax.set_xlabel("Task")
    ax.set_ylabel("Final Task Score")
    ax.set_title("Final Performance")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(tasks)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    
    # 右图: 触发效率 (improvement / n_triggers)
    ax = axes[1]
    efficiencies = {s: [] for s in strategies}
    
    for task in tasks:
        for strategy in strategies:
            if strategy in data[task]:
                rounds = data[task][strategy]
                initial = rounds[0]["pre_score"]
                final = rounds[-1]["post_score"]
                n_triggers = sum(1 for r in rounds if r["triggered"])
                improvement = final - initial
                efficiency = improvement / max(n_triggers, 1)
                efficiencies[strategy].append(efficiency)
            else:
                efficiencies[strategy].append(0)
    
    for i, strategy in enumerate(strategies):
        bars = ax.bar(
            x + i * width, efficiencies[strategy], width,
            label=STRATEGY_LABELS[strategy],
            color=STRATEGY_COLORS[strategy],
            alpha=0.8,
        )
    
    ax.set_xlabel("Task")
    ax.set_ylabel("Trigger Efficiency\n(Score improvement per trigger)")
    ax.set_title("Trigger Efficiency (higher = better)")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(tasks)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    output_path = Path(output_dir) / "fig5_trigger_efficiency.png"
    plt.savefig(output_path)
    plt.savefig(output_path.with_suffix(".pdf"))
    print(f"Saved: {output_path}")
    plt.close()


def plot_difficulty_heatmap(data: dict, output_dir: str) -> None:
    """绘制分难度适应热力图."""
    tasks = list(data.keys())
    
    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 4))
    if len(tasks) == 1:
        axes = [axes]
    
    for ax, task_name in zip(axes, tasks):
        task_data = data[task_name]
        
        # 收集所有难度级别
        diff_levels = set()
        for strategy_data in task_data.values():
            for r in strategy_data:
                diff_levels.update(r["scores_by_diff"].keys())
        diff_levels = sorted(diff_levels)
        
        # 构建热力图数据 (learned 策略)
        if "learned" in task_data:
            learned_data = task_data["learned"]
            n_rounds = len(learned_data)
            heatmap_data = np.zeros((len(diff_levels), n_rounds))
            
            for j, r in enumerate(learned_data):
                for i, diff in enumerate(diff_levels):
                    heatmap_data[i, j] = r["scores_by_diff"].get(diff, 0)
            
            im = ax.imshow(
                heatmap_data, cmap="YlGn", aspect="auto",
                vmin=0, vmax=1,
            )
            
            ax.set_xticks(range(n_rounds))
            ax.set_xticklabels([f"R{i+1}" for i in range(n_rounds)], fontsize=8)
            ax.set_yticks(range(len(diff_levels)))
            ax.set_yticklabels(diff_levels)
            ax.set_xlabel("Adaptation Round")
            ax.set_ylabel("Difficulty")
            ax.set_title(f"{task_name} — Score by Difficulty")
            
            # 添加数值标注
            for i in range(len(diff_levels)):
                for j in range(n_rounds):
                    val = heatmap_data[i, j]
                    color = "white" if val > 0.5 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                           fontsize=7, color=color)
            
            plt.colorbar(im, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    output_path = Path(output_dir) / "fig5_difficulty_heatmap.png"
    plt.savefig(output_path)
    plt.savefig(output_path.with_suffix(".pdf"))
    print(f"Saved: {output_path}")
    plt.close()


def plot_combined_figure(data: dict, output_dir: str) -> None:
    """绘制组合大图 (论文 Figure 5)."""
    fig = plt.figure(figsize=(12, 8))
    
    # 布局: 上排 3 个适应曲线, 下排 2 个统计图
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.2, 1], hspace=0.35, wspace=0.3)
    
    tasks = list(data.keys())
    
    # 上排: 三个任务的适应曲线
    for i, task_name in enumerate(tasks):
        ax = fig.add_subplot(gs[0, i])
        task_data = data[task_name]
        
        for strategy in ["learned", "fixed", "periodic", "random"]:
            if strategy not in task_data:
                continue
            
            rounds = task_data[strategy]
            episodes = []
            scores = []
            cum_episodes = 0
            
            for r in rounds:
                cum_episodes += r["episodes_this_round"]
                episodes.append(cum_episodes)
                scores.append(r["post_score"])
            
            ax.plot(
                episodes, scores,
                color=STRATEGY_COLORS[strategy],
                linestyle=STRATEGY_LINESTYLES[strategy],
                linewidth=2.5 if strategy == "learned" else 1.5,
                label=STRATEGY_LABELS[strategy],
                marker="o" if strategy == "learned" else None,
                markersize=4,
                alpha=0.9 if strategy == "learned" else 0.7,
            )
        
        ax.set_xlabel("Task Episodes", fontsize=10)
        ax.set_ylabel("Task Score", fontsize=10)
        ax.set_title(task_name, fontsize=12, fontweight="bold")
        ax.legend(loc="lower right", framealpha=0.9, fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # 标注初始 score
        initial_score = task_data["learned"][0]["pre_score"]
        ax.axhline(y=initial_score, color="black", linestyle=":", alpha=0.3, linewidth=1)
    
    # 下排左: 触发效率对比
    ax = fig.add_subplot(gs[1, :2])
    strategies = ["learned", "fixed", "periodic", "random"]
    x = np.arange(len(tasks))
    width = 0.18
    
    for i, strategy in enumerate(strategies):
        efficiencies = []
        for task in tasks:
            if strategy in data[task]:
                rounds = data[task][strategy]
                initial = rounds[0]["pre_score"]
                final = rounds[-1]["post_score"]
                n_triggers = sum(1 for r in rounds if r["triggered"])
                improvement = final - initial
                efficiency = improvement / max(n_triggers, 1)
                efficiencies.append(efficiency)
            else:
                efficiencies.append(0)
        
        bars = ax.bar(
            x + i * width, efficiencies, width,
            label=STRATEGY_LABELS[strategy],
            color=STRATEGY_COLORS[strategy],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        
        # 在柱子上标注数值
        for bar, eff in zip(bars, efficiencies):
            if strategy == "learned":
                ax.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                    f"{eff:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold"
                )
    
    ax.set_xlabel("Task", fontsize=10)
    ax.set_ylabel("Trigger Efficiency\n(Score improvement per trigger)", fontsize=10)
    ax.set_title("Trigger Efficiency (higher = fewer triggers for same gain)", fontsize=11, fontweight="bold")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(tasks, fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    
    # 下排右: 触发次数统计
    ax = fig.add_subplot(gs[1, 2])
    trigger_counts = {s: [] for s in strategies}
    
    for task in tasks:
        for strategy in strategies:
            if strategy in data[task]:
                rounds = data[task][strategy]
                n_triggers = sum(1 for r in rounds if r["triggered"])
                trigger_counts[strategy].append(n_triggers)
            else:
                trigger_counts[strategy].append(0)
    
    # 堆叠柱状图
    bottom = np.zeros(len(tasks))
    for strategy in strategies:
        counts = trigger_counts[strategy]
        bars = ax.bar(
            x, counts, width * 0.8,
            label=STRATEGY_LABELS[strategy],
            color=STRATEGY_COLORS[strategy],
            alpha=0.85,
            bottom=bottom,
            edgecolor="white",
            linewidth=0.5,
        )
        bottom += np.array(counts)
    
    ax.set_xlabel("Task", fontsize=10)
    ax.set_ylabel("Total Triggers", fontsize=10)
    ax.set_title("Total Triggers (fewer = more efficient)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    
    plt.tight_layout()
    output_path = Path(output_dir) / "fig5_agent_online_adapt.png"
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.with_suffix(".pdf"))
    print(f"Saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="可视化 Agent 在线适应实验")
    parser.add_argument("--input-dir", default="results/online_adapt", help="输入数据目录")
    parser.add_argument("--output-dir", default="results/figures", help="输出图片目录")
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print(f"Loading data from {args.input_dir}...")
    data = load_latest_data(args.input_dir)
    print(f"Loaded tasks: {list(data.keys())}")
    
    # 生成图表
    print("\nGenerating figures...")
    plot_adaptation_curves(data, args.output_dir)
    plot_trigger_efficiency(data, args.output_dir)
    plot_difficulty_heatmap(data, args.output_dir)
    plot_combined_figure(data, args.output_dir)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
