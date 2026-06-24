#!/usr/bin/env python
"""Qwen3-14B 激进量化跳变检测实验.

使用更激进的量化策略来检测跳变：
1. 量化更多投影层（q_proj, k_proj, v_proj, o_proj）
2. 使用更低的量化位数（2-bit, 3-bit）
3. 测试深层网络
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
    import torch.nn as nn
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
    """加载Qwen3-14B模型."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"加载模型: {model_path}")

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


def aggressive_quantize_layer(
    model: nn.Module,
    layer_idx: int,
    quant_ratio: float,
    bits: int = 2,
    quant_all_projs: bool = True,
) -> nn.Module:
    """激进量化：量化多个投影层.

    Args:
        model: 模型
        layer_idx: 层索引
        quant_ratio: 量化比例
        bits: 量化位数（更激进：2-bit）
        quant_all_projs: 是否量化所有投影层
    """
    layer = model.model.layers[layer_idx]

    # 保存原始权重
    if not hasattr(model, "_agg_original_weights"):
        model._agg_original_weights = {}

    original_weights = {
        "q_proj": layer.self_attn.q_proj.weight.data.clone(),
        "k_proj": layer.self_attn.k_proj.weight.data.clone(),
        "v_proj": layer.self_attn.v_proj.weight.data.clone(),
        "o_proj": layer.self_attn.o_proj.weight.data.clone(),
    }

    projs_to_quant = ["q_proj", "k_proj", "v_proj", "o_proj"] if quant_all_projs else ["q_proj"]

    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    for proj_name in projs_to_quant:
        weight = getattr(layer.self_attn, proj_name).weight
        num_neurons = weight.shape[0]
        num_quant = int(num_neurons * quant_ratio)

        # 量化前num_quant个神经元
        for neuron_idx in range(num_quant):
            row = weight.data[neuron_idx]
            max_val = row.abs().max()

            if max_val > 0:
                scale = max_val / qmax
                q_row = torch.clamp(
                    torch.round(row / scale), qmin, qmax
                )
                weight.data[neuron_idx] = q_row * scale

    model._agg_original_weights[layer_idx] = original_weights

    return model


def restore_layer_aggressive(
    model: nn.Module,
    layer_idx: int,
):
    """恢复层的原始权重."""
    if hasattr(model, "_agg_original_weights"):
        if layer_idx in model._agg_original_weights:
            layer = model.model.layers[layer_idx]
            originals = model._agg_original_weights[layer_idx]

            layer.self_attn.q_proj.weight.data = originals["q_proj"]
            layer.self_attn.k_proj.weight.data = originals["k_proj"]
            layer.self_attn.v_proj.weight.data = originals["v_proj"]
            layer.self_attn.o_proj.weight.data = originals["o_proj"]


def run_aggressive_experiment(
    model: nn.Module,
    tokenizer,
    test_samples: list[dict],
    ratios: list[float],
    bits_list: list[int],
    layer_indices: list[int],
):
    """运行激进量化实验.

    核心改进：保存FP16输出，对比量化后的输出差异。
    """
    results = {}

    for layer_idx in layer_indices:
        logger.info(f"=== 测试层 {layer_idx} ===")
        layer_results = {}

        for bits in bits_list:
            bits_results = []

            # 先保存FP16输出（作为基准）
            fp_outputs = []
            for sample in test_samples:
                with torch.no_grad():
                    # 确保模型在FP16模式下
                    output = model(**sample)
                    if hasattr(output, "logits"):
                        fp_outputs.append(output.logits.detach().clone())
                    else:
                        fp_outputs.append(output.detach().clone())

            for ratio in ratios:
                logger.info(f"  位数={bits}bit, 比例={ratio:.0%}")

                # 激进量化
                model = aggressive_quantize_layer(
                    model, layer_idx, ratio, bits=bits, quant_all_projs=True
                )

                # 计算输出相似度
                similarities = []
                euclidean_dists = []

                for i, sample in enumerate(test_samples):
                    with torch.no_grad():
                        quant_output = model(**sample)
                        if hasattr(quant_output, "logits"):
                            quant_logits = quant_output.logits
                        else:
                            quant_logits = quant_output

                        # 检查NaN/Inf
                        if torch.isnan(quant_logits).any() or torch.isinf(quant_logits).any():
                            similarities.append(0.0)  # 完全崩溃
                            euclidean_dists.append(float('inf'))
                            logger.warning(f"    检测到NaN/Inf，模型已崩溃！")
                            continue

                        fp_logits = fp_outputs[i].to(quant_logits.device)

                        # 余弦相似度
                        cos_sim = (fp_logits * quant_logits).sum() / (
                            torch.norm(fp_logits) * torch.norm(quant_logits) + 1e-8
                        )
                        similarities.append(cos_sim.item())

                        # 欧氏距离
                        euc_dist = torch.norm(fp_logits - quant_logits).item()
                        euclidean_dists.append(euc_dist)

                avg_similarity = sum(similarities) / len(similarities) if similarities else 1.0
                avg_euclidean = sum(euclidean_dists) / len(euclidean_dists) if euclidean_dists else 0.0

                # 计算误差梯度（相对于FP16）
                error = 1.0 - avg_similarity

                bits_results.append({
                    "ratio": ratio,
                    "similarity": avg_similarity,
                    "euclidean_distance": avg_euclidean,
                    "error": error,
                })

                logger.info(f"    相似度={avg_similarity:.4f}, 误差={error:.4f}")

                # 恢复
                restore_layer_aggressive(model, layer_idx)

            layer_results[f"{bits}bit"] = bits_results

        results[layer_idx] = layer_results

    return results


def main():
    parser = argparse.ArgumentParser(description="Qwen3-14B激进量化实验")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    parser.add_argument("--model-path", type=str,
                        default="/home/wangsf/maosw/used/model/qwen3_14B")
    parser.add_argument("--ratios", type=str,
                        default="0.3,0.5,0.7,1.0")
    parser.add_argument("--bits", type=str,
                        default="2,3,4")
    parser.add_argument("--layers", type=str,
                        default="15,25,35")  # 测试深层
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--output", type=str,
                        default="./results/qwen14b_aggressive.json")

    args = parser.parse_args()

    ratios = [float(r) for r in args.ratios.split(",")]
    bits_list = [int(b) for b in args.bits.split(",")]
    layer_indices = [int(l) for l in args.layers.split(",")]

    # 加载模型
    model, tokenizer = load_qwen14b(args.device, args.model_path)

    # 准备测试样本
    test_texts = ["What is the capital of France?"][:args.samples]
    test_samples = []
    for text in test_texts:
        inputs = tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(args.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        test_samples.append(inputs)

    # 运行实验
    results = run_aggressive_experiment(
        model=model,
        tokenizer=tokenizer,
        test_samples=test_samples,
        ratios=ratios,
        bits_list=bits_list,
        layer_indices=layer_indices,
    )

    # 打印结果
    print("\n" + "=" * 80)
    print("Qwen3-14B 激进量化实验结果")
    print("=" * 80)

    for layer_idx in sorted(results.keys()):
        layer_results = results[layer_idx]
        print(f"\n=== 层 {layer_idx} ===")

        for bits_key in sorted(layer_results.keys()):
            bits_results = layer_results[bits_key]
            print(f"\n{bits_key}:")
            for r in bits_results:
                print(f"  比例 {r['ratio']:.0%}: 相似度 = {r['similarity']:.4f}")

    # 保存结果
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
