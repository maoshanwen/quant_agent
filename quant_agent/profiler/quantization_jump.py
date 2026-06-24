"""量化跳变检测 - 量化过程中的即刻劣变研究.

核心研究问题：
- 在量化过程中，某些层的量化误差不是渐进积累的
- 而是会出现突然的"跳变"（突变/Jump）
- 这种跳变是量化后性能劣化的根本原因

学术贡献：
1. **发现现象**：首次系统性研究量化过程中的跳变现象
2. **理论分析**：为什么会发生跳变？哪些因素影响跳变？
3. **预测方法**：如何预测跳变发生的层？
4. **缓解策略**：如何避免跳变？

研究假设：
- H1: 量化跳变与网络的深度有关（越深层越容易跳变）
- H2: 跳变与激活值的分布变化有关（outlier、偏移）
- H3: 跳变与注意力机制的敏感性有关
- H4: 跳变可以通过链式追踪提前预测

参考现象：
- ResNet的"degradation problem"：深层网络训练困难
- Transformer的"attention collapse"：注意力模式崩溃
- 量化的"precision cliff"：精度下降的悬崖点
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING, Callable, Tuple, List
from enum import Enum
import numpy as np

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


class JumpType(Enum):
    """跳变类型."""
    GRADUAL = "gradual"  # 渐进劣化（正常）
    SUDDEN = "sudden"  # 突然跳变（异常）
    CUMULATIVE = "cumulative"  # 累积性跳变
    CASCADING = "cascading"  # 级联跳变


@dataclass
class LayerJumpMetrics:
    """单层跳变指标."""
    layer_idx: int

    # 核心指标
    quantization_error: float = 0.0  # 量化误差
    error_gradient: float = 0.0  # 误差梯度（相对于上一层的变化率）

    # 跳变检测
    is_jump: bool = False  # 是否发生跳变
    jump_type: JumpType = JumpType.GRADUAL  # 跳变类型
    jump_magnitude: float = 0.0  # 跳变幅度

    # 上下文指标
    activation_range_change: float = 0.0  # 激活值范围变化
    outlier_count_change: float = 0.0  # 异常值数量变化
    attention_entropy_change: Optional[float] = None  # 注意力熵变化

    # 预测因子
    predicted_jump_prob: float = 0.0  # 预测的跳变概率


@dataclass
class JumpAnalysis:
    """跳变分析结果."""
    jump_layers: List[int]  # 发生跳变的层
    jump_types: Dict[int, JumpType]  # 各层的跳变类型
    critical_layers: List[int]  # 关键层（跳变后的第一层）

    # 理论分析
    primary_cause: str  # 主要原因
    secondary_causes: List[str]  # 次要原因

    # 统计
    total_jumps: int  # 总跳变数
    avg_jump_magnitude: float  # 平均跳变幅度
    max_jump_magnitude: float  # 最大跳变幅度


class QuantizationJumpDetector:
    """量化跳变检测器.

    核心功能：
    1. 检测量化过程中的跳变
    2. 分析跳变的原因
    3. 预测跳变发生的层
    """

    def __init__(
        self,
        jump_threshold: float = 2.0,  # 跳变阈值（标准差倍数）
        window_size: int = 3,  # 滑动窗口大小
    ):
        """
        Args:
            jump_threshold: 跳变检测阈值
            window_size: 用于计算误差梯度的窗口大小
        """
        self.jump_threshold = jump_threshold
        self.window_size = window_size

    def detect_jumps(
        self,
        model_fp,
        model_quant,
        input_data: dict,
    ) -> JumpAnalysis:
        """检测量化跳变.

        Args:
            model_fp: FP16模型
            model_quant: 量化模型
            input_data: 输入数据

        Returns:
            跳变分析结果
        """
        logger.info("Detecting quantization jumps...")

        # Step 1: 收集各层的量化误差
        layer_errors = self._collect_layer_errors(
            model_fp, model_quant, input_data
        )

        # Step 2: 计算误差梯度
        error_gradients = self._compute_error_gradients(layer_errors)

        # Step 3: 检测跳变
        jump_metrics = self._detect_jump_points(
            layer_errors, error_gradients
        )

        # Step 4: 分析跳变
        analysis = self._analyze_jumps(jump_metrics)

        return analysis

    def _collect_layer_errors(
        self,
        model_fp,
        model_quant,
        input_data: dict,
    ) -> Dict[int, float]:
        """收集各层的量化误差."""
        import torch

        layer_outputs_fp = {}
        layer_outputs_quant = {}

        # 注册hooks
        hooks_fp = self._register_hooks(model_fp, layer_outputs_fp, "fp")
        hooks_quant = self._register_hooks(model_quant, layer_outputs_quant, "quant")

        try:
            # 前向传播
            model_fp.eval()
            with torch.no_grad():
                _ = model_fp(**{k: v for k, v in input_data.items()
                              if isinstance(v, (torch.Tensor, int, float, bool))})

            model_quant.eval()
            with torch.no_grad():
                _ = model_quant(**{k: v for k, v in input_data.items()
                                 if isinstance(v, (torch.Tensor, int, float, bool))})

        finally:
            for h in hooks_fp:
                h.remove()
            for h in hooks_quant:
                h.remove()

        # 计算各层误差
        layer_errors = {}
        for layer_idx in layer_outputs_fp.keys():
            if layer_idx in layer_outputs_quant:
                error = self._compute_error(
                    layer_outputs_fp[layer_idx],
                    layer_outputs_quant[layer_idx]
                )
                layer_errors[layer_idx] = error

        return layer_errors

    def _register_hooks(
        self,
        model,
        outputs_dict: Dict,
        tag: str,
    ) -> List:
        """注册前向钩子."""
        hooks = []

        def make_hook(layer_idx, layer_name):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                outputs_dict[layer_idx] = out.detach().cpu()
            return hook_fn

        for name, module in model.named_modules():
            if self._is_quantizable_layer(module):
                layer_idx = self._extract_layer_idx(name)
                hooks.append(module.register_forward_hook(make_hook(layer_idx, name)))

        return hooks

    def _compute_error(self, fp_output, quant_output) -> float:
        """计算量化误差."""
        import torch

        # Flatten
        fp_flat = fp_output.flatten()
        quant_flat = quant_output.flatten()

        # 归一化均方误差
        mse = ((fp_flat - quant_flat) ** 2).mean()
        range_val = fp_flat.abs().max() - fp_flat.abs().min()

        if range_val > 0:
            normalized_mse = mse / (range_val ** 2)
        else:
            normalized_mse = 0.0

        return float(normalized_mse)

    def _compute_error_gradients(
        self,
        layer_errors: Dict[int, float],
    ) -> Dict[int, float]:
        """计算误差梯度.

        梯度 = 当前层误差 - 前一层误差
        """
        gradients = {}
        sorted_layers = sorted(layer_errors.keys())

        for i in range(1, len(sorted_layers)):
            curr_layer = sorted_layers[i]
            prev_layer = sorted_layers[i - 1]

            gradient = layer_errors[curr_layer] - layer_errors[prev_layer]
            gradients[curr_layer] = gradient

        # 第一层的梯度设为0
        if sorted_layers:
            gradients[sorted_layers[0]] = 0.0

        return gradients

    def _detect_jump_points(
        self,
        layer_errors: Dict[int, float],
        error_gradients: Dict[int, float],
    ) -> List[LayerJumpMetrics]:
        """检测跳变点.

        跳变定义：误差梯度显著大于平均梯度
        """
        metrics = []
        sorted_layers = sorted(layer_errors.keys())

        # 计算梯度的统计量
        gradients = [error_gradients.get(idx, 0.0) for idx in sorted_layers]
        mean_grad = np.mean(gradients)
        std_grad = np.std(gradients)

        for layer_idx in sorted_layers:
            error = layer_errors[layer_idx]
            gradient = error_gradients.get(layer_idx, 0.0)

            # 检测跳变：梯度超过阈值倍数的标准差
            if std_grad > 0:
                z_score = abs(gradient - mean_grad) / std_grad
                is_jump = z_score > self.jump_threshold
            else:
                is_jump = False
                z_score = 0.0

            # 确定跳变类型
            if is_jump:
                if gradient > mean_grad + self.jump_threshold * std_grad:
                    jump_type = JumpType.SUDDEN
                elif gradient < mean_grad - self.jump_threshold * std_grad:
                    jump_type = JumpType.GRADUAL
                else:
                    jump_type = JumpType.CUMULATIVE
            else:
                jump_type = JumpType.GRADUAL

            metrics.append(LayerJumpMetrics(
                layer_idx=layer_idx,
                quantization_error=error,
                error_gradient=gradient,
                is_jump=is_jump,
                jump_type=jump_type,
                jump_magnitude=float(z_score),
                activation_range_change=0.0,  # 需要额外计算
                outlier_count_change=0.0,  # 需要额外计算
                predicted_jump_prob=0.0,  # 需要预测模型
            ))

        return metrics

    def _analyze_jumps(self, jump_metrics: List[LayerJumpMetrics]) -> JumpAnalysis:
        """分析跳变."""
        jump_layers = [m.layer_idx for m in jump_metrics if m.is_jump]
        jump_types = {m.layer_idx: m.jump_type for m in jump_metrics if m.is_jump}

        # 找出关键层（跳变后的层）
        critical_layers = []
        for i, m in enumerate(jump_metrics):
            if m.is_jump and i + 1 < len(jump_metrics):
                critical_layers.append(jump_metrics[i + 1].layer_idx)

        # 计算统计
        jump_magnitudes = [m.jump_magnitude for m in jump_metrics if m.is_jump]
        if jump_magnitudes:
            avg_magnitude = np.mean(jump_magnitudes)
            max_magnitude = np.max(jump_magnitudes)
        else:
            avg_magnitude = 0.0
            max_magnitude = 0.0

        # 分析原因
        if jump_layers:
            primary_cause = self._diagnose_cause(jump_metrics, jump_layers)
        else:
            primary_cause = "no_jump_detected"

        return JumpAnalysis(
            jump_layers=jump_layers,
            jump_types=jump_types,
            critical_layers=critical_layers,
            primary_cause=primary_cause,
            secondary_causes=[],
            total_jumps=len(jump_layers),
            avg_jump_magnitude=float(avg_magnitude),
            max_jump_magnitude=float(max_magnitude),
        )

    def _diagnose_cause(
        self,
        jump_metrics: List[LayerJumpMetrics],
        jump_layers: List[int],
    ) -> str:
        """诊断跳变原因."""
        # 统计跳变类型
        jump_type_counts = {}
        for layer_idx in jump_layers:
            for m in jump_metrics:
                if m.layer_idx == layer_idx:
                    jump_type_counts[m.jump_type] = \
                        jump_type_counts.get(m.jump_type, 0) + 1
                    break

        # 主要跳变类型
        if jump_type_counts:
            main_type = max(jump_type_counts.items(), key=lambda x: x[1])[0]
        else:
            main_type = JumpType.GRADUAL

        # 根据类型给出原因
        if main_type == JumpType.SUDDEN:
            return "sudden_quantization_error_spike"
        elif main_type == JumpType.CUMULATIVE:
            return "cumulative_error_accumulation"
        elif main_type == JumpType.CASCADING:
            return "error_cascading_effect"
        else:
            return "gradual_error_increase"

    def _is_quantizable_layer(self, module) -> bool:
        """判断是否是可量化的层."""
        return hasattr(module, "weight") or \
               "Linear" in type(module).__name__ or \
               "Conv2d" in type(module).__name__

    def _extract_layer_idx(self, name: str) -> int:
        """从名称中提取层索引."""
        try:
            parts = name.split(".")
            for part in parts:
                if part.isdigit():
                    return int(part)
            return hash(name) % 1000
        except:
            return hash(name) % 1000


class JumpPredictor:
    """跳变预测器.

    核心功能：
    1. 预测哪些层容易发生跳变
    2. 分析跳变的影响因子
    3. 给出避免跳变的建议

    研究问题：
    - 深层网络更容易跳变吗？
    - 什么因素导致跳变？
    - 能否提前预测跳变？
    """

    def __init__(self):
        self.jump_factors = {
            "depth": 0.3,  # 深度因子
            "outlier_ratio": 0.25,  # 异常值比例因子
            "activation_skew": 0.2,  # 激活值偏斜因子
            "attention_concentration": 0.15,  # 注意力集中度因子
            "weight_magnitude": 0.1,  # 权重大小因子
        }

    def predict_jump_probability(
        self,
        layer_idx: int,
        total_layers: int,
        layer_input: Optional["torch.Tensor"] = None,
        layer_weight: Optional["torch.Tensor"] = None,
    ) -> float:
        """预测跳变概率.

        Args:
            layer_idx: 层索引
            total_layers: 总层数
            layer_input: 层输入（可选）
            layer_weight: 层权重（可选）

        Returns:
            跳变概率 (0-1)
        """
        score = 0.0

        # 因子1: 深度（越深层越容易跳变）
        depth_ratio = layer_idx / max(total_layers, 1)
        depth_score = depth_ratio * self.jump_factors["depth"]
        score += depth_score

        # 因子2: 异常值比例
        if layer_input is not None:
            outlier_ratio = self._compute_outlier_ratio(layer_input)
            outlier_score = outlier_ratio * self.jump_factors["outlier_ratio"]
            score += outlier_score

        # 因子3: 激活值偏斜
        if layer_input is not None:
            skewness = self._compute_skewness(layer_input)
            skew_score = abs(skewness) * self.jump_factors["activation_skew"]
            score += skew_score

        # 因子4: 权重大小
        if layer_weight is not None:
            weight_magnitude = layer_weight.abs().mean().item()
            norm_magnitude = min(weight_magnitude / 10.0, 1.0)  # 归一化
            magnitude_score = norm_magnitude * self.jump_factors["weight_magnitude"]
            score += magnitude_score

        return min(score, 1.0)

    def _compute_outlier_ratio(self, tensor: "torch.Tensor") -> float:
        """计算异常值比例."""
        import torch

        mean = tensor.mean()
        std = tensor.std()
        threshold = mean + 6 * std
        outliers = (tensor.abs() > threshold).float()
        return float(outliers.mean())

    def _compute_skewness(self, tensor: "torch.Tensor") -> float:
        """计算偏斜度."""
        import torch

        flat = tensor.flatten()
        mean = flat.mean()
        std = flat.std()
        if std < 1e-8:
            return 0.0

        skew = ((flat - mean) / std).pow(3).mean()
        return float(skew)


class JumpTheoryAnalyzer:
    """跳变理论分析器.

    理论问题：
    1. 为什么会发生跳变？
    2. 跳变与网络结构的关系？
    3. 跳变与量化精度的关系？

    理论框架：
    - 误差传播理论
    - 网络深度与稳定性
    - 量化与表达能力
    """

    def __init__(self):
        pass

    def analyze_depth_stability(
        self,
        jump_analysis: JumpAnalysis,
        total_layers: int,
    ) -> Dict:
        """分析深度稳定性.

        研究问题：深层网络更容易跳变吗？
        """
        jump_layers = jump_analysis.jump_layers

        if not jump_layers:
            return {"conclusion": "no_jumps_detected"}

        # 统计跳变在不同深度的分布
        shallow_jumps = sum(1 for l in jump_layers if l < total_layers * 0.3)
        medium_jumps = sum(1 for l in jump_layers if total_layers * 0.3 <= l < total_layers * 0.7)
        deep_jumps = sum(1 for l in jump_layers if l >= total_layers * 0.7)

        return {
            "total_layers": total_layers,
            "shallow_jumps": shallow_jumps,
            "medium_jumps": medium_jumps,
            "deep_jumps": deep_jumps,
            "conclusion": self._depth_conclusion(shallow_jumps, medium_jumps, deep_jumps),
        }

    def _depth_conclusion(
        self,
        shallow: int,
        medium: int,
        deep: int,
    ) -> str:
        """得出深度结论."""
        total = shallow + medium + deep
        if total == 0:
            return "no_jumps"

        if deep > shallow and deep > medium:
            return "jumps_increase_with_depth"
        elif shallow > deep:
            return "jumps_concentrated_in_shallow_layers"
        else:
            return "jumps_distributed_across_depth"

    def analyze_precision_sensitivity(
        self,
        fp_model,
        quant_models: Dict[int, "nn.Module"],  # 不同精度的量化模型
        input_data: dict,
    ) -> Dict:
        """分析精度敏感性.

        研究问题：跳变与量化精度的关系？
        """
        results = {}

        # 对不同精度的模型检测跳变
        for bits, model in quant_models.items():
            detector = QuantizationJumpDetector()
            analysis = detector.detect_jumps(fp_model, model, input_data)
            results[bits] = {
                "total_jumps": analysis.total_jumps,
                "avg_jump_magnitude": analysis.avg_jump_magnitude,
                "jump_layers": analysis.jump_layers,
            }

        return results


def compare_jump_patterns(
    fp_model,
    quant_models: Dict[str, "nn.Module"],
    test_samples: List[dict],
) -> Dict:
    """比较不同量化方法的跳变模式.

    Args:
        fp_model: FP16模型
        quant_models: 不同量化方法 {method_name: model}
        test_samples: 测试样本

    Returns:
        跳变模式比较结果
    """
    detector = QuantizationJumpDetector()

    results = {}
    for method, model in quant_models.items():
        all_jumps = []
        all_magnitudes = []

        for sample in test_samples[:10]:  # 采样10个样本
            try:
                analysis = detector.detect_jumps(fp_model, model, sample)
                all_jumps.extend(analysis.jump_layers)
                all_magnitudes.append(analysis.avg_jump_magnitude)
            except Exception as e:
                logger.debug(f"Failed to analyze {method}: {e}")
                continue

        results[method] = {
            "avg_jumps_per_sample": len(all_jumps) / max(len(test_samples), 1),
            "avg_magnitude": np.mean(all_magnitudes) if all_magnitudes else 0.0,
            "common_jump_layers": all_jumps,
        }

    return results
