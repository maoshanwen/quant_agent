"""量化跳变检测 - MVP实验.

核心问题：随着量化神经元比例渐进增加，量化误差是否会突然跳变？

实验设计：
1. 单层内渐进量化：固定某层，渐进增加被量化的神经元比例（10%, 20%, ..., 100%）
2. 链式追踪：记录每层的误差梯度
3. 跳变检测：找出跳变临界点

输出：
- 每层的跳变临界点（量化比例）
- 最敏感的层
- 跳变模式分析

Usage:
    python -m quant_agent.experiments.jump_threshold_mvp \\
        --model qwen2-7b \\
        --sample "What is the capital of France?" \\
        --bits 4 \\
        --output ./results/jump_mvp.json
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable
from pathlib import Path

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

from quant_agent.profiler.chain_trace import ChainTraceRecorder, SampleTrace
from quant_agent.profiler.quantization_jump import QuantizationJumpDetector, JumpType

logger = logging.getLogger(__name__)


@dataclass
class LayerResult:
    """单层实验结果."""
    layer_idx: int
    layer_name: str

    # 不同量化比例的结果
    ratio_results: list[dict] = field(default_factory=list)
    # 每个元素: {"quant_ratio": float, "accuracy": float, "jump_detected": bool, ...}

    # 跳变分析
    jump_threshold: Optional[float] = None  # 跳变临界点（None表示无跳变）
    sensitivity: str = "unknown"  # high/medium/low


@dataclass
class MVPResults:
    """MVP实验完整结果."""
    model_name: str
    target_bits: int
    sample_id: str

    # 所有层的结果
    layer_results: list[LayerResult] = field(default_factory=list)

    # 汇总分析
    most_sensitive_layers: list[int] = field(default_factory=list)
    robust_layers: list[int] = field(default_factory=list)

    # 跳变统计
    total_layers_with_jumps: int = 0
    avg_jump_threshold: float = 0.0


class AtomicLayerQuantizer:
    """原子级层量化器 - 只量化指定层的指定神经元.

    这是MVP实验的核心工具。
    """

    def __init__(self, device: str = "cpu"):
        self.device = device

    def quantize_layer_neurons(
        self,
        model,
        layer_idx: int,
        neuron_indices: list[int],
        bits: int = 4,
        layer_type: str = "q_proj",  # q_proj, k_proj, v_proj, o_proj
    ) -> torch.nn.Module:
        """只量化指定层的指定神经元.

        Args:
            model: 原始模型
            layer_idx: 层索引
            neuron_indices: 要量化的神经元索引
            bits: 量化位数
            layer_type: 投影层类型

        Returns:
            量化后的模型（原地修改）
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for quantization")

        # 获取目标层
        target_layer = model.model.layers[layer_idx]

        # 根据layer_type选择权重矩阵
        if layer_type == "q_proj":
            weight = target_layer.self_attn.q_proj.weight
        elif layer_type == "k_proj":
            weight = target_layer.self_attn.k_proj.weight
        elif layer_type == "v_proj":
            weight = target_layer.self_attn.v_proj.weight
        elif layer_type == "o_proj":
            weight = target_layer.self_attn.o_proj.weight
        else:
            raise ValueError(f"Unknown layer_type: {layer_type}")

        # 克隆原始权重（用于恢复）
        original_weight = weight.data.clone()

        # 创建量化掩码
        num_neurons = weight.shape[0]
        mask = torch.zeros(num_neurons, dtype=torch.bool, device=weight.device)
        mask[neuron_indices] = True

        # 只量化mask=True的神经元
        quantized_weight = self._quantize_with_mask(weight, mask, bits)

        # 更新权重
        weight.data = quantized_weight

        # 保存原始权重，用于后续恢复
        if not hasattr(model, "_jump_mvp_original_weights"):
            model._jump_mvp_original_weights = {}
        model._jump_mvp_original_weights[(layer_idx, layer_type)] = original_weight

        return model

    def restore_layer(
        self,
        model,
        layer_idx: int,
        layer_type: str = "q_proj",
    ) -> torch.nn.Module:
        """恢复层的原始权重."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required")

        if hasattr(model, "_jump_mvp_original_weights"):
            key = (layer_idx, layer_type)
            if key in model._jump_mvp_original_weights:
                target_layer = model.model.layers[layer_idx]

                if layer_type == "q_proj":
                    target_layer.self_attn.q_proj.weight.data = \
                        model._jump_mvp_original_weights[key]
                elif layer_type == "k_proj":
                    target_layer.self_attn.k_proj.weight.data = \
                        model._jump_mvp_original_weights[key]
                elif layer_type == "v_proj":
                    target_layer.self_attn.v_proj.weight.data = \
                        model._jump_mvp_original_weights[key]
                elif layer_type == "o_proj":
                    target_layer.self_attn.o_proj.weight.data = \
                        model._jump_mvp_original_weights[key]

        return model

    def _quantize_with_mask(
        self,
        weight: torch.Tensor,
        mask: torch.Tensor,
        bits: int,
    ) -> torch.Tensor:
        """只量化mask=True的神经元."""
        quantized = weight.clone()

        # 对称量化范围
        qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1

        # 对每个神经元（行）
        for neuron_idx in range(weight.shape[0]):
            if mask[neuron_idx]:
                # 量化这一行
                row = weight[neuron_idx]
                max_val = row.abs().max()

                if max_val > 0:
                    scale = max_val / qmax
                    q_row = torch.clamp(
                        torch.round(row / scale), qmin, qmax
                    )
                    quantized[neuron_idx] = q_row * scale

        return quantized


def compute_layer_accuracy(
    model_fp,
    model_quant,
    input_data: dict,
) -> float:
    """计算模型准确率（用输出相似度作为代理指标）.

    对于没有标准答案的样本，使用FP16和量化模型的输出相似度。
    """
    if not TORCH_AVAILABLE:
        return 0.0

    model_fp.eval()
    model_quant.eval()

    with torch.no_grad():
        fp_output = model_fp(**{k: v for k, v in input_data.items()
                              if isinstance(v, (torch.Tensor, int, float, bool))})
        quant_output = model_quant(**{k: v for k, v in input_data.items()
                                    if isinstance(v, (torch.Tensor, int, float, bool))})

    # 提取logits
    if hasattr(fp_output, "logits"):
        fp_logits = fp_output.logits.flatten()
        quant_logits = quant_output.logits.flatten()
    else:
        fp_logits = fp_output.flatten()
        quant_logits = quant_output.flatten()

    # 余弦相似度
    similarity = (fp_logits * quant_logits).sum() / (
        torch.norm(fp_logits) * torch.norm(quant_logits) + 1e-8
    )

    return similarity.item()


def compute_error_gradient_from_trace(trace: SampleTrace) -> dict:
    """从追踪记录计算误差梯度.

    Args:
        trace: 样本追踪记录

    Returns:
        {"gradients": {layer_idx: gradient}, "max_gradient": max_value}
    """
    if not trace.layer_metrics:
        return {"gradients": {}, "max_gradient": 0.0}

    gradients = {}

    # 用相似度作为误差指标（1 - 相似度 = 误差）
    similarities = {}
    for m in trace.layer_metrics:
        if m.embedding_cosine_sim is not None:
            similarities[m.layer_idx] = m.embedding_cosine_sim
        else:
            similarities[m.layer_idx] = 1.0

    # 计算梯度（误差变化率）
    sorted_layers = sorted(similarities.keys())
    for i in range(1, len(sorted_layers)):
        curr_layer = sorted_layers[i]
        prev_layer = sorted_layers[i - 1]

        curr_error = 1.0 - similarities[curr_layer]
        prev_error = 1.0 - similarities[prev_layer]

        gradients[curr_layer] = curr_error - prev_error

    if sorted_layers:
        gradients[sorted_layers[0]] = 0.0

    max_gradient = max(abs(g) for g in gradients.values()) if gradients else 0.0

    return {"gradients": gradients, "max_gradient": max_gradient}


def run_jump_threshold_mvp(
    model,
    model_name: str,
    input_data: dict,
    sample_id: str,
    quant_ratios: list[float] | None = None,
    target_bits: int = 4,
    layer_indices: list[int] | None = None,
    device: str = "cpu",
    progress_callback: Callable | None = None,
) -> MVPResults:
    """运行跳变阈值MVP实验.

    Args:
        model: FP16基准模型
        model_name: 模型名称
        input_data: 输入数据
        sample_id: 样本ID
        quant_ratios: 量化比例序列
        target_bits: 目标量化位数
        layer_indices: 要测试的层索引（None=全部）
        device: 设备
        progress_callback: 进度回调

    Returns:
        MVP实验结果
    """
    if quant_ratios is None:
        quant_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    if not TORCH_AVAILABLE or not NUMPY_AVAILABLE:
        raise RuntimeError("PyTorch and NumPy are required")

    results = MVPResults(
        model_name=model_name,
        target_bits=target_bits,
        sample_id=sample_id,
    )

    # 获取层数
    num_layers = len(model.model.layers)
    hidden_size = model.config.hidden_size

    if layer_indices is None:
        layer_indices = list(range(num_layers))

    # 初始化工具
    quantizer = AtomicLayerQuantizer(device=device)
    recorder = ChainTraceRecorder(device=device)
    jump_detector = QuantizationJumpDetector(jump_threshold=2.0)

    logger.info(f"开始MVP实验: {num_layers}层, {len(quant_ratios)}个量化比例")

    # 逐层扫描
    for layer_idx in layer_indices:
        if progress_callback:
            progress_callback(layer_idx, num_layers, f"扫描第{layer_idx}层")

        layer_name = f"model.layers.{layer_idx}"
        layer_result = LayerResult(layer_idx=layer_idx, layer_name=layer_name)

        logger.info(f"=== 分析第 {layer_idx}/{num_layers} 层 ===")

        for ratio in quant_ratios:
            # 计算要量化的神经元数量
            num_quant = int(hidden_size * ratio)
            neurons_to_quantize = list(range(num_quant))

            # 量化
            model_quant = quantizer.quantize_layer_neurons(
                model,
                layer_idx=layer_idx,
                neuron_indices=neurons_to_quantize,
                bits=target_bits,
            )

            # 链式追踪
            trace = recorder.trace_sample(
                model_fp=model,
                model_quant=model_quant,
                sample_id=f"{sample_id}_L{layer_idx}_R{ratio:.1f}",
                input_data=input_data,
            )

            # 计算误差梯度
            grad_info = compute_error_gradient_from_trace(trace)

            # 计算准确率（相似度）
            accuracy = compute_layer_accuracy(model, model_quant, input_data)

            # 跳变检测（用误差梯度判断）
            is_jump = grad_info["max_gradient"] > 0.05  # 阈值可调

            ratio_result = {
                "quant_ratio": ratio,
                "accuracy": accuracy,
                "jump_detected": is_jump,
                "max_error_gradient": grad_info["max_gradient"],
                "output_similarity": trace.output_similarity or 0.0,
            }

            layer_result.ratio_results.append(ratio_result)

            logger.debug(
                f"  比例={ratio:.1%}, 准确率={accuracy:.3f}, "
                f"跳变={is_jump}, 最大梯度={grad_info['max_gradient']:.4f}"
            )

            # 恢复原始权重
            quantizer.restore_layer(model, layer_idx)

        # 分析该层的跳变临界点
        layer_result = analyze_layer_jump_threshold(layer_result)
        results.layer_results.append(layer_result)

    # 汇总分析
    results = analyze_overall_results(results)

    return results


def analyze_layer_jump_threshold(layer_result: LayerResult) -> LayerResult:
    """分析单层的跳变临界点.

    找到第一次出现跳变的量化比例。
    """
    # 按quant_ratio排序
    sorted_results = sorted(
        layer_result.ratio_results, key=lambda x: x["quant_ratio"]
    )

    # 找到第一个跳变点
    for result in sorted_results:
        if result["jump_detected"]:
            layer_result.jump_threshold = result["quant_ratio"]
            break

    # 判断敏感度
    threshold = layer_result.jump_threshold or 1.0
    if threshold < 0.3:
        layer_result.sensitivity = "high"
    elif threshold < 0.7:
        layer_result.sensitivity = "medium"
    else:
        layer_result.sensitivity = "low"

    return layer_result


def analyze_overall_results(results: MVPResults) -> MVPResults:
    """汇总分析所有结果.

    找出最敏感的层和最鲁棒的层。
    """
    # 按跳变阈值排序
    layers_with_threshold = [
        (lr.layer_idx, lr.jump_threshold or 1.0, lr.sensitivity)
        for lr in results.layer_results
    ]

    # 排序：阈值越小越敏感
    layers_with_threshold.sort(key=lambda x: x[1])

    # 最敏感的3层
    results.most_sensitive_layers = [
        x[0] for x in layers_with_threshold[:3]
    ]

    # 鲁棒层（无跳变或阈值>0.8）
    results.robust_layers = [
        x[0] for x in layers_with_threshold if x[1] > 0.8
    ]

    # 统计
    layers_with_jumps = [x for x in layers_with_threshold if x[1] < 1.0]
    results.total_layers_with_jumps = len(layers_with_jumps)

    if layers_with_jumps:
        results.avg_jump_threshold = sum(x[1] for x in layers_with_jumps) / len(layers_with_jumps)

    return results


def print_results(results: MVPResults):
    """打印实验结果."""
    print("\n" + "=" * 60)
    print(f"跳变阈值MVP实验结果 - {results.model_name}")
    print("=" * 60)

    print(f"\n样本ID: {results.sample_id}")
    print(f"量化位数: {results.target_bits}bit")
    print(f"测试层数: {len(results.layer_results)}")

    print(f"\n汇总统计:")
    print(f"  - 有跳变的层数: {results.total_layers_with_jumps}/{len(results.layer_results)}")
    print(f"  - 平均跳变阈值: {results.avg_jump_threshold:.1%}")

    print(f"\n最敏感的层: {results.most_sensitive_layers}")
    for layer_idx in results.most_sensitive_layers:
        layer_result = next(lr for lr in results.layer_results if lr.layer_idx == layer_idx)
        if layer_result.jump_threshold:
            print(f"  层 {layer_idx}: 跳变阈值={layer_result.jump_threshold:.1%}, "
                  f"敏感度={layer_result.sensitivity}")

    print(f"\n鲁棒层（阈值>80%）: {results.robust_layers[:5]}")

    print("\n逐层详情:")
    print(f"{'层':>4} | {'跳变阈值':>10} | {'敏感度':>8} | {'说明'}")
    print("-" * 60)

    for lr in sorted(results.layer_results, key=lambda x: x.layer_idx):
        if lr.jump_threshold:
            threshold_str = f"{lr.jump_threshold:.1%}"
        else:
            threshold_str = "N/A"

        note = ""
        if lr.layer_idx in results.most_sensitive_layers:
            note = "⚠️ 高敏感"
        elif lr.layer_idx in results.robust_layers:
            note = "✅ 鲁棒"

        print(f"{lr.layer_idx:4d} | {threshold_str:>10} | {lr.sensitivity:^8} | {note}")

    print("=" * 60)


def save_results(results: MVPResults, output_path: str):
    """保存结果到JSON文件."""

    def convert_value(v):
        """转换值为JSON可序列化的格式."""
        if hasattr(v, 'item'):  # Tensor scalar
            return v.item()
        elif isinstance(v, (list, tuple)):
            return [convert_value(x) for x in v]
        elif isinstance(v, dict):
            return {k: convert_value(val) for k, val in v.items()}
        else:
            return v

    # 转换为可序列化的格式
    data = {
        "model_name": results.model_name,
        "target_bits": results.target_bits,
        "sample_id": results.sample_id,
        "most_sensitive_layers": results.most_sensitive_layers,
        "robust_layers": results.robust_layers,
        "total_layers_with_jumps": results.total_layers_with_jumps,
        "avg_jump_threshold": results.avg_jump_threshold,
        "layer_results": [
            {
                "layer_idx": lr.layer_idx,
                "layer_name": lr.layer_name,
                "jump_threshold": lr.jump_threshold,
                "sensitivity": lr.sensitivity,
                "ratio_results": convert_value(lr.ratio_results),
            }
            for lr in results.layer_results
        ],
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    logger.info(f"结果已保存到: {output_path}")


def main():
    """命令行入口."""
    parser = argparse.ArgumentParser(
        description="量化跳变检测MVP实验"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型名称或路径",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default="What is the capital of France?",
        help="测试样本（文本）",
    )
    parser.add_argument(
        "--sample-id",
        type=str,
        default="mvp_sample",
        help="样本ID",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=4,
        help="目标量化位数",
    )
    parser.add_argument(
        "--ratios",
        type=str,
        default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
        help="量化比例序列（逗号分隔）",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="要测试的层索引（逗号分隔，None=全部）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/jump_mvp.json",
        help="输出文件路径",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="设备",
    )

    args = parser.parse_args()

    # 解析参数
    quant_ratios = [float(x) for x in args.ratios.split(",")]
    layer_indices = (
        [int(x) for x in args.layers.split(",")]
        if args.layers else None
    )

    # 加载模型
    logging.info(f"加载模型: {args.model}")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float16,
            device_map=args.device,
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model)

        # 准备输入
        inputs = tokenizer(args.sample, return_tensors="pt")
        input_data = {
            k: v.to(args.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    except ImportError:
        logging.error("需要安装 transformers: pip install transformers")
        return
    except Exception as e:
        logging.error(f"加载模型失败: {e}")
        return

    # 运行实验
    results = run_jump_threshold_mvp(
        model=model,
        model_name=args.model,
        input_data=input_data,
        sample_id=args.sample_id,
        quant_ratios=quant_ratios,
        target_bits=args.bits,
        layer_indices=layer_indices,
        device=args.device,
    )

    # 打印结果
    print_results(results)

    # 保存结果
    save_results(results, args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
