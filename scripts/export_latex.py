#!/usr/bin/env python3
"""将实验结果导出为 LaTeX 表格的便捷脚本."""

import argparse
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant_agent.governor import export_to_latex


def main():
    parser = argparse.ArgumentParser(description="导出量化实验结果为 LaTeX 表格")
    parser.add_argument(
        "--registry-dir",
        type=str,
        default=None,
        help="注册表目录 (默认从配置文件读取)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/nvidia_a100.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="",
        help="模型名称 (用于表格标题)",
    )
    parser.add_argument(
        "--cluster-id",
        type=str,
        default="default",
        help="集群 ID",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录 (默认为 registry_dir/latex)",
    )

    args = parser.parse_args()

    # 如果没有指定 registry_dir，从配置文件读取
    if args.registry_dir is None:
        from quant_agent.config.loader import load_config
        config = load_config(args.config)
        args.registry_dir = config.registry_dir

    output_path = export_to_latex(
        registry_dir=args.registry_dir,
        model_name=args.model_name,
        cluster_id=args.cluster_id,
        output_dir=args.output_dir,
    )

    print(f"LaTeX results exported to: {output_path}")
    print("\n使用方法:")
    print(f"  1. 在 LaTeX 文档中包含: \\input{{{output_path}}}")
    print(f"  2. 或直接复制内容到你的 .tex 文件")


if __name__ == "__main__":
    main()
