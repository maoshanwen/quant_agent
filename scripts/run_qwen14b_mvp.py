#!/usr/bin/env python
"""Qwen3-14B 跳变检测MVP实验.

针对Qwen3-14B优化的跳变检测实验：
1. 内存优化：逐层处理，避免OOM
2. 针对性的阈值配置
3. 简化的实验流程

Usage:
    # GPU模式（推荐）
    python scripts/run_qwen14b_mvp.py --device cuda

    # CPU模式（慢但可用于测试）
    python scripts/run_qwen14b_mvp.py --device cpu --layers 0,1,2,3,4,5,6,7
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import logging
from pathlib import Path

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("错误: 需要安装 PyTorch")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_qwen14b(device: str = "cuda", model_path: str = "/home/wangsf/maosw/used/model/qwen3_14B"):
    """加载Qwen3-14B模型.

    Args:
        device: 设备
        model_path: 模型路径

    Returns:
        (model, tokenizer)
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        logger.error("需要安装 transformers: pip install transformers")
        sys.exit(1)

    logger.info(f"加载模型: {model_path}")

    # 加载模型（使用半精度节省内存）
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map=device if device != "cpu" else None,
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    if device == "cpu":
        model = model.to(device)

    logger.info(f"模型已加载到: {device}")
    logger.info(f"模型层数: {len(model.model.layers)}")
    logger.info(f"隐藏层维度: {model.config.hidden_size}")

    return model, tokenizer


def atomic_quantize_layer(
    model: torch.nn.Module,
    layer_idx: int,
    neuron_ratio: float,
    bits: int = 4,
) -> torch.nn.Module:
    """原子级量化指定层.

    只量化该层的部分神经元（按比例）。

    Args:
        model: 模型
        layer_idx: 层索引
        neuron_ratio: 要量化的神经元比例（0-1）
        bits: 量化位数

    Returns:
        量化后的模型（原地修改）
    """
    layer = model.model.layers[layer_idx]

    # 获取目标权重（这里量化q_proj）
    weight = layer.self_attn.q_proj.weight
    original_weight = weight.data.clone()

    num_neurons = weight.shape[0]
    num_quant = int(num_neurons * neuron_ratio)

    if num_quant == 0:
        return model

    # 创建掩码（量化前num_quant个神经元）
    # 实际应用中可以按重要性排序
    mask = torch.zeros(num_neurons, dtype=torch.bool, device=weight.device)
    mask[:num_quant] = True

    # 量化
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    quantized = weight.clone()

    for neuron_idx in range(num_neurons):
        if mask[neuron_idx]:
            row = weight[neuron_idx]
            max_val = row.abs().max()

            if max_val > 0:
                scale = max_val / qmax
                q_row = torch.clamp(
                    torch.round(row / scale), qmin, qmax
                )
                quantized[neuron_idx] = q_row * scale

    weight.data = quantized

    # 保存原始权重用于恢复
    if not hasattr(model, "_mvp_original_weights"):
        model._mvp_original_weights = {}
    model._mvp_original_weights[layer_idx] = original_weight

    return model


def restore_layer(
    model: torch.nn.Module,
    layer_idx: int,
):
    """恢复层的原始权重."""
    if hasattr(model, "_mvp_original_weights"):
        if layer_idx in model._mvp_original_weights:
            layer = model.model.layers[layer_idx]
            layer.self_attn.q_proj.weight.data = model._mvp_original_weights[layer_idx]


def run_layer_sweep(
    model: torch.nn.Module,
    layer_idx: int,
    ratios: list[float],
    input_data: dict,
    detector,
) -> list[dict]:
    """对单层进行渐进量化实验.

    Args:
        model: 模型
        layer_idx: 层索引
        ratios: 量化比例序列
        input_data: 输入数据
        detector: 跳变检测器

    Returns:
        每个比例的结果列表
    """
    results = []

    for ratio in ratios:
        logger.debug(f"层 {layer_idx}, 比例 {ratio:.1%}")

        # 量化
        model = atomic_quantize_layer(model, layer_idx, ratio, bits=4)

        # 检测跳变
        jump_results = detector.trace_and_detect(
            model_fp=model,  # 这里的model_fp应该是原始FP16模型
            model_quant=model,
            input_data=input_data,
            layer_indices=[layer_idx],
        )

        # 提取该层的结果
        layer_result = jump_results.get(layer_idx)
        if layer_result:
            results.append({
                "ratio": ratio,
                "is_jump": layer_result.is_jump,
                "cosine_similarity": layer_result.cosine_similarity,
                "gradient_z_score": layer_result.gradient_z_score,
                "jump_confidence": layer_result.jump_confidence,
                "satisfied_criteria": [c.value for c in layer_result.satisfied_criteria],
            })

        # 恢复
        restore_layer(model, layer_idx)

    return results


def run_mvp_experiment(
    model: torch.nn.Module,
    tokenizer,
    test_samples: list[dict],
    ratios: list[float],
    layer_indices: list[int] | None,
    device: str,
):
    """运行完整MVP实验.

    Args:
        model: 模型
        tokenizer: 分词器
        test_samples: 测试样本列表
        ratios: 量化比例序列
        layer_indices: 要测试的层
        device: 设备
    """
    from quant_agent.experiments.jump_detection import Qwen14BJumpDetector, print_jump_results

    detector = Qwen14BJumpDetector(device=device)

    num_layers = len(model.model.layers)

    if layer_indices is None:
        layer_indices = list(range(num_layers))

    logger.info(f"开始实验: {len(layer_indices)}层, {len(ratios)}个比例, {len(test_samples)}个样本")

    all_results = {}

    for layer_idx in layer_indices:
        logger.info(f"=== 测试层 {layer_idx}/{num_layers} ===")

        layer_results = []

        for sample in test_samples:
            sample_results = run_layer_sweep(
                model=model,
                layer_idx=layer_idx,
                ratios=ratios,
                input_data=sample,
                detector=detector,
            )
            layer_results.append(sample_results)

        # 汇总该层的结果
        all_results[layer_idx] = layer_results

    return all_results


def analyze_jump_threshold(layer_results: list[list[dict]]) -> float | None:
    """分析单层的跳变临界点.

    找到第一个跳变点的比例。
    """
    # 按样本平均
    for result_by_sample in zip(*layer_results):
        # 检查是否所有样本都跳变
        all_jump = all(r["is_jump"] for r in result_by_sample)

        if all_jump:
            # 返回这个比例
            return result_by_sample[0]["ratio"]

    return None


def print_final_results(
    results: dict[int, list[list[dict]]],
    ratios: list[float],
):
    """打印最终结果."""
    print("\n" + "=" * 80)
    print("Qwen3-14B 跳变检测MVP实验结果")
    print("=" * 80)

    print(f"\n量化比例序列: {[f'{r:.0%}' for r in ratios]}")

    print(f"\n{'层':>4} | {'跳变阈值':>10} | {'敏感度':>8} | {'说明'}")
    print("-" * 80)

    jump_thresholds = {}

    for layer_idx in sorted(results.keys()):
        threshold = analyze_jump_threshold(results[layer_idx])
        jump_thresholds[layer_idx] = threshold

        if threshold is None:
            sensitivity = "low"
            note = "✅ 鲁棒"
        elif threshold < 0.3:
            sensitivity = "high"
            note = "⚠️ 高敏感"
        elif threshold < 0.7:
            sensitivity = "medium"
            note = ""
        else:
            sensitivity = "low"
            note = ""

        threshold_str = f"{threshold:.1%}" if threshold else "N/A"

        print(f"{layer_idx:4d} | {threshold_str:>10} | {sensitivity:^8} | {note}")

    # 统计
    with_jumps = [l for l, t in jump_thresholds.items() if t is not None]
    without_jumps = [l for l, t in jump_thresholds.items() if t is None]

    print("\n" + "-" * 80)
    print(f"有跳变的层: {len(with_jumps)}/{len(jump_thresholds)}")
    print(f"无跳变的层: {len(without_jumps)}")

    if with_jumps:
        avg_threshold = sum(jump_thresholds[l] for l in with_jumps) / len(with_jumps)
        print(f"平均跳变阈值: {avg_threshold:.1%}")

        most_sensitive = sorted(with_jumps, key=lambda x: jump_thresholds[x])[:3]
        print(f"最敏感的层: {most_sensitive}")

    print("=" * 80)

    return jump_thresholds


def main():
    parser = argparse.ArgumentParser(description="Qwen3-14B跳变检测MVP实验")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="设备 (cuda/cpu)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-14B",
        help="模型名称",
    )
    parser.add_argument(
        "--ratios",
        type=str,
        default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
        help="量化比例序列",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="要测试的层（逗号分隔）",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="测试样本数量",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/qwen14b_jump_mvp.json",
        help="输出文件",
    )

    args = parser.parse_args()

    # 检查CUDA
    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA不可用，切换到CPU")
        args.device = "cpu"

    # 解析参数
    ratios = [float(r) for r in args.ratios.split(",")]
    layer_indices = (
        [int(l) for l in args.layers.split(",")]
        if args.layers else None
    )

    # 加载模型
    logger.info(f"加载模型: {args.model}")
    model, tokenizer = load_qwen14b(args.device)

    # 准备测试样本
    test_texts = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
        "Write a short poem about technology.",
     ][:args.samples]

    test_samples = []
    for text in test_texts:
        inputs = tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(args.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        test_samples.append(inputs)

    # 运行实验
    results = run_mvp_experiment(
        model=model,
        tokenizer=tokenizer,
        test_samples=test_samples,
        ratios=ratios,
        layer_indices=layer_indices,
        device=args.device,
    )

    # 打印结果
    jump_thresholds = print_final_results(results, ratios)

    # 保存结果
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    output_data = {
        "model": args.model,
        "device": args.device,
        "ratios": ratios,
        "jump_thresholds": {str(k): v for k, v in jump_thresholds.items()},
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(f"结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
