#!/usr/bin/env python
"""可视化跳变检测实验结果."""

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_results(filepath: str) -> dict:
    """加载实验结果."""
    with open(filepath, "r") as f:
        return json.load(f)


def plot_similarity_curves(results: dict, output_path: str = None):
    """绘制相似度曲线图."""
    layers = sorted([int(k) for k in results.keys()])
    bits_list = ["2bit", "3bit", "4bit"]

    fig, axes = plt.subplots(len(bits_list), 1, figsize=(10, 12))
    if len(bits_list) == 1:
        axes = [axes]

    colors = plt.cm.viridis(np.linspace(0, 1, len(layers)))

    for i, bits in enumerate(bits_list):
        ax = axes[i]

        for layer_idx, color in zip(layers, colors):
            layer_data = results[str(layer_idx)][bits]

            ratios = [r["ratio"] for r in layer_data]
            similarities = [r["similarity"] for r in layer_data]

            ax.plot(ratios, similarities, "o-", label=f"Layer {layer_idx}",
                   color=color, linewidth=2, markersize=6)

        ax.set_xlabel("Quantization Ratio", fontsize=12)
        ax.set_ylabel("Similarity", fontsize=12)
        ax.set_title(f"{bits} Quantization - Similarity vs Ratio", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        ax.set_ylim([0.99, 1.0])

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"图表已保存到: {output_path}")
    else:
        plt.show()


def plot_gradient_heatmap(results: dict, output_path: str = None):
    """绘制相似度梯度热力图.

    梯度 = (sim[i] - sim[i-1]) / (ratio[i] - ratio[i-1])
    """
    layers = sorted([int(k) for k in results.keys()])
    bits_list = ["2bit", "3bit", "4bit"]

    fig, axes = plt.subplots(1, len(bits_list), figsize=(15, 4))
    if len(bits_list) == 1:
        axes = [axes]

    for i, bits in enumerate(bits_list):
        ax = axes[i]

        # 计算梯度矩阵
        gradients = []
        for layer_idx in layers:
            layer_data = results[str(layer_idx)][bits]
            similarities = [r["similarity"] for r in layer_data]
            ratios = [r["ratio"] for r in layer_data]

            # 计算梯度
            layer_gradients = []
            for j in range(1, len(similarities)):
                grad = (similarities[j] - similarities[j-1]) / (ratios[j] - ratios[j-1])
                layer_gradients.append(grad)

            gradients.append(layer_gradients)

        # 绘制热力图
        gradients = np.array(gradients)
        ratio_labels = [f"{r:.0%}" for r in ratios[1:]]

        im = ax.imshow(gradients, aspect="auto", cmap="RdYlGn_r", vmin=-0.1, vmax=0)

        ax.set_xticks(range(len(ratio_labels)))
        ax.set_xticklabels(ratio_labels)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels([f"L{l}" for l in layers])

        ax.set_xlabel("Quantization Ratio", fontsize=12)
        ax.set_ylabel("Layer", fontsize=12)
        ax.set_title(f"{bits} - Similarity Gradient", fontsize=14, fontweight="bold")

        fig.colorbar(im, ax=ax, label="Gradient (drop per ratio)")

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"图表已保存到: {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="可视化跳变检测实验结果")
    parser.add_argument("--input", type=str, required=True,
                        help="实验结果JSON文件路径")
    parser.add_argument("--output-dir", type=str, default="./results/figures",
                        help="输出目录")
    parser.add_argument("--format", type=str, default="png",
                        choices=["png", "svg", "pdf"],
                        help="图片格式")

    args = parser.parse_args()

    # 创建输出目录
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # 加载结果
    results = load_results(args.input)

    # 生成图表
    base_path = Path(args.output_dir) / f"jump_detection"

    print("生成相似度曲线图...")
    plot_similarity_curves(results, str(base_path) + f"_similarity.{args.format}")

    print("生成梯度热力图...")
    plot_gradient_heatmap(results, str(base_path) + f"_gradient.{args.format}")

    print(f"\n所有图表已保存到: {args.output_dir}")


if __name__ == "__main__":
    main()
