#!/usr/bin/env python
"""Qwen3-14B 跳变检测实验 - 修复版.

核心改进：
1. 对每个层单独测试：先保存FP16输出，然后量化，再对比
2. 正确处理NaN/Inf
3. 检测"模型崩溃"作为跳变的一种形式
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


def quantize_projections(
    layer: nn.Module,
    quant_ratio: float,
    bits: int = 2,
    projs: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj"],
):
    """量化指定层的投影层.

    Returns:
        量化后的权重字典 {proj_name: quantized_weight}
    """
    quantized_weights = {}
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    for proj_name in projs:
        weight = getattr(layer.self_attn, proj_name).weight.data.clone()
        num_neurons = weight.shape[0]
        num_quant = int(num_neurons * quant_ratio)

        # 量化前num_quant个神经元
        for neuron_idx in range(num_quant):
            row = weight[neuron_idx]
            max_val = row.abs().max()

            if max_val > 0:
                scale = max_val / qmax
                q_row = torch.clamp(
                    torch.round(row / scale), qmin, qmax
                )
                weight[neuron_idx] = q_row * scale

        quantized_weights[proj_name] = weight

    return quantized_weights


def test_layer_with_quantization(
    model: nn.Module,
    layer_idx: int,
    input_data: dict,
    quant_ratio: float,
    bits: int = 2,
):
    """测试单层在不同量化程度下的表现.

    流程：
    1. 保存原始权重
    2. 获取FP16输出
    3. 量化并获取量化输出
    4. 恢复权重
    5. 计算差异
    """
    layer = model.model.layers[layer_idx]

    # 1. 保存原始权重
    original_weights = {
        "q_proj": layer.self_attn.q_proj.weight.data.clone(),
        "k_proj": layer.self_attn.k_proj.weight.data.clone(),
        "v_proj": layer.self_attn.v_proj.weight.data.clone(),
        "o_proj": layer.self_attn.o_proj.weight.data.clone(),
    }

    # 2. 获取FP16输出
    model.eval()
    with torch.no_grad():
        fp_output = model(**input_data)
        if hasattr(fp_output, "logits"):
            fp_logits = fp_output.logits.detach().clone()
        else:
            fp_logits = fp_output.detach().clone()

    # 3. 量化
    quantized_weights = quantize_projections(layer, quant_ratio, bits)

    # 应用量化权重
    for proj_name, weight in quantized_weights.items():
        getattr(layer.self_attn, proj_name).weight.data = weight

    # 4. 获取量化输出
    model.eval()
    with torch.no_grad():
        try:
            quant_output = model(**input_data)
            if hasattr(quant_output, "logits"):
                quant_logits = quant_output.logits
            else:
                quant_logits = quant_output

            # 检查NaN/Inf
            has_nan = torch.isnan(quant_logits).any()
            has_inf = torch.isinf(quant_logits).any()

            if has_nan or has_inf:
                similarity = 0.0
                euclidean_dist = float('inf')
                is_crashed = True
            else:
                # 移到同一设备并展平 (转为float32避免溢出)
                quant_logits = quant_logits.to(fp_logits.device)
                fp_flat = fp_logits.flatten().to(torch.float32)
                quant_flat = quant_logits.flatten().to(torch.float32)

                # 余弦相似度 (确保维度匹配)
                if fp_flat.shape == quant_flat.shape:
                    dot_product = (fp_flat * quant_flat).sum()
                    norm_fp = torch.norm(fp_flat)
                    norm_quant = torch.norm(quant_flat)
                    denominator = norm_fp * norm_quant + 1e-8

                    if denominator > 0 and not torch.isnan(dot_product):
                        cos_sim = dot_product / denominator
                        similarity = float(cos_sim.clamp(-1, 1))
                    else:
                        similarity = 0.0
                else:
                    similarity = 0.0

                # 欧氏距离 (使用展平的tensor)
                if fp_flat.shape == quant_flat.shape:
                    euc_dist = torch.norm(fp_flat - quant_flat)
                    euclidean_dist = float(euc_dist)
                else:
                    euclidean_dist = float('inf')

                is_crashed = False

        except Exception as e:
            logger.error(f"前向传播失败: {e}")
            similarity = 0.0
            euclidean_dist = float('inf')
            is_crashed = True

    # 5. 恢复权重
    for proj_name, weight in original_weights.items():
        getattr(layer.self_attn, proj_name).weight.data = weight

    return {
        "similarity": similarity,
        "euclidean_distance": euclidean_dist,
        "is_crashed": is_crashed,
    }


def run_jump_detection_experiment(
    model: nn.Module,
    tokenizer,
    test_text: str,
    layer_indices: list[int],
    ratios: list[float],
    bits_list: list[int],
):
    """运行跳变检测实验."""
    # 准备输入
    inputs = tokenizer(test_text, return_tensors="pt")
    inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}

    results = {}

    for layer_idx in layer_indices:
        logger.info(f"\n=== 测试层 {layer_idx} ===")

        layer_results = {}

        for bits in bits_list:
            bits_key = f"{bits}bit"
            bits_results = []

            for ratio in ratios:
                logger.info(f"  测试 {bits_key}, 比例={ratio:.0%}")

                result = test_layer_with_quantization(
                    model=model,
                    layer_idx=layer_idx,
                    input_data=inputs,
                    quant_ratio=ratio,
                    bits=bits,
                )

                result["ratio"] = ratio
                result["bits"] = bits

                # 打印结果
                if result["is_crashed"]:
                    logger.info(f"    ⚠️ 模型崩溃！相似度=0.0")
                else:
                    logger.info(f"    相似度={result['similarity']:.4f}, "
                              f"欧氏距离={result['euclidean_distance']:.4f}")

                bits_results.append(result)

            layer_results[bits_key] = bits_results

        results[layer_idx] = layer_results

    return results


def analyze_jumps(results: dict, ratios: list[float]):
    """分析跳变.

    跳变定义：
    1. 模型崩溃（相似度=0） - 严重跳变
    2. 相似度突然下降（梯度>阈值）
    """
    print("\n" + "=" * 80)
    print("跳变分析结果")
    print("=" * 80)

    for layer_idx in sorted(results.keys()):
        layer_results = results[layer_idx]
        print(f"\n=== 层 {layer_idx} ===")

        for bits_key in sorted(layer_results.keys()):
            bits_results = layer_results[bits_key]
            print(f"\n{bits_key}:")

            similarities = [r["similarity"] for r in bits_results]
            crashed = [r["is_crashed"] for r in bits_results]

            # 检测崩溃点
            crash_points = [ratios[i] for i, c in enumerate(crashed) if c]

            if crash_points:
                print(f"  ⚠️ 崩溃点: {[f'{cp:.0%}' for cp in crash_points]}")
            else:
                # 检测相似度跳变
                prev_sim = 1.0
                for i, sim in enumerate(similarities):
                    if sim > 0:  # 非崩溃
                        sim_drop = prev_sim - sim
                        if sim_drop > 0.1:  # 相似度下降超过10%
                            print(f"  跳变点: {ratios[i]:.0%} (下降={sim_drop:.2%})")
                        prev_sim = sim
                    else:
                        print(f"  {ratios[i]:.0%}: 崩溃")

            # 打印详细数据
            print(f"  详细数据:")
            for r in bits_results:
                status = "💥 崩溃" if r["is_crashed"] else f"✅ {r['similarity']:.4f}"
                print(f"    {r['ratio']:.0%}: {status}")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-14B跳变检测实验")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model-path", type=str,
                        default="/home/wangsf/maosw/used/model/qwen3_14B")
    parser.add_argument("--ratios", type=str,
                        default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--bits", type=str, default="2,3,4")
    parser.add_argument("--layers", type=str,
                        default="10,15,20,25,30,35")
    parser.add_argument("--test-text", type=str,
                        default="What is the capital of France?")
    parser.add_argument("--output", type=str,
                        default="./results/qwen14b_jump_detection.json")

    args = parser.parse_args()

    ratios = [float(r) for r in args.ratios.split(",")]
    bits_list = [int(b) for b in args.bits.split(",")]
    layer_indices = [int(l) for l in args.layers.split(",")]

    # 加载模型
    model, tokenizer = load_qwen14b(args.device, args.model_path)

    # 运行实验
    results = run_jump_detection_experiment(
        model=model,
        tokenizer=tokenizer,
        test_text=args.test_text,
        layer_indices=layer_indices,
        ratios=ratios,
        bits_list=bits_list,
    )

    # 分析跳变
    analyze_jumps(results, ratios)

    # 保存结果
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
