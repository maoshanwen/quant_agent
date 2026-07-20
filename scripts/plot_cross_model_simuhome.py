#!/usr/bin/env python3
"""跨模型 SimuHome 分层难度对比图 — 论文 Figure 6 / Appendix.

展示"任务难度放大量化损伤"跨模型一致成立.

数据来源:
    - Qwen3-14B: results/cross_model_simuhome_qwen.json (或论文 Table 1 手动填入)
    - Llama 3.1 8B: results/cross_model_simuhome_llama.json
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
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# 论文 Table 1 已有的 FP16 数据 (Qwen3-14B)
QWEN_FP16 = {"L1": 0.75, "L2": 0.70, "L3": 0.05, "L4": 0.00}


def load_results(input_dir: str = "results") -> dict:
    """加载跨模型结果."""
    results = {}
    input_path = Path(input_dir)
    
    # Llama
    llama_path = input_path / "cross_model_simuhome_llama.json"
    if llama_path.exists():
        with open(llama_path) as f:
            data = json.load(f)
        results["Llama 3.1 8B (FP16)"] = {
            k: v["score"] for k, v in data["llama3.1_8b_instruct"].items()
            if k in ["L1", "L2", "L3", "L4"]
        }
    
    # Qwen (from paper Table 1)
    results["Qwen3-14B (FP16)"] = QWEN_FP16
    
    return results


def plot_cross_model_difficulty(results: dict, output_dir: str) -> None:
    """绘制跨模型难度放大对比图."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    
    difficulties = ["L1", "L2", "L3", "L4"]
    x = np.arange(len(difficulties))
    colors = ["#2c3e50", "#e74c3c", "#3498db", "#27ae60"]
    
    # 左图: 折线图 — 各模型 L1→L4 score 变化
    ax = axes[0]
    for i, (model_name, scores) in enumerate(results.items()):
        y = [scores.get(d, 0) for d in difficulties]
        ax.plot(
            x, y,
            marker="o", markersize=6, linewidth=2,
            color=colors[i], label=model_name,
        )
        # 标注数值
        for j, v in enumerate(y):
            ax.annotate(
                f"{v:.2f}", (j, v),
                textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8,
            )
    
    ax.set_xticks(x)
    ax.set_xticklabels(difficulties)
    ax.set_xlabel("Difficulty Level")
    ax.set_ylabel("SimuHome Score")
    ax.set_title("Task Difficulty Amplifies Quantization Damage\n(Cross-Model Evidence)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    
    # 添加 collapse zone 标注
    ax.axhspan(0, 0.1, alpha=0.1, color="red")
    ax.text(3.5, 0.05, "Collapse\nzone", fontsize=8, color="red",
            ha="center", va="center", alpha=0.6)
    
    # 右图: 柱状图 — 各模型各难度的 score 对比
    ax = axes[1]
    width = 0.35
    models = list(results.keys())
    
    for i, model_name in enumerate(models):
        scores = results[model_name]
        y = [scores.get(d, 0) for d in difficulties]
        bars = ax.bar(
            x + i * width, y, width,
            label=model_name, color=colors[i], alpha=0.8,
        )
    
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(difficulties)
    ax.set_xlabel("Difficulty Level")
    ax.set_ylabel("SimuHome Score")
    ax.set_title("Per-Model Score by Difficulty")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    output_path = Path(output_dir) / "fig6_cross_model_difficulty.png"
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.with_suffix(".pdf"))
    print(f"Saved: {output_path}")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="results")
    parser.add_argument("--output-dir", default="results/figures")
    args = parser.parse_args()
    
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    results = load_results(args.input_dir)
    print(f"Loaded models: {list(results.keys())}")
    
    for model_name, scores in results.items():
        print(f"\n{model_name}:")
        for d in ["L1", "L2", "L3", "L4"]:
            print(f"  {d}: {scores.get(d, 0):.3f}")
    
    plot_cross_model_difficulty(results, args.output_dir)


if __name__ == "__main__":
    main()
