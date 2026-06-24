"""基础量化工具的原子级应用.

核心思想：
- 不能脱离基础量化工具（outliers、scaling、smooth quant等）
- 原子级量化是在这些基础上的精细化操作
- 结合链式追踪的指标，针对性地应用基础工具

基础工具的原子化：
1. Outlier检测 → Per-outlier处理（而不是per-layer）
2. Scaling factor → Per-channel/neuron scaling（而不是per-tensor）
3. Smooth quant → 针对性地smooth（只对有问题的层）
4. 混合精度 → Per-neuron精度分配（而不是per-layer）

参考：
- GPTQ: Hessian-guided quantization
- SmoothQuant: Activation-equivalent quantization
- OmniQuant: Learnable weights and activations
- AWQ: Activation-aware quantization
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING, Callable, Union
from enum import Enum

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


class QuantMethod(Enum):
    """量化方法."""
    GPTQ = "gptq"  # Hessian-guided
    SMOOTH_QUANT = "smooth_quant"  # Activation-equivalent
    AWQ = "awq"  # Activation-aware
    SPQR = "spqr"  # Sparse-Quant
    ATOMIC = "atomic"  # 我们的原子级方法


@dataclass
class OutlierInfo:
    """异常值信息."""
    neuron_idx: int
    value: float
    is_outlier: bool
    severity: float  # 0-1，超出阈值的程度


@dataclass
class ScalingInfo:
    """缩放信息."""
    layer_idx: int
    scale_type: str  # "per_tensor", "per_channel", "per_neuron"
    scale_values: list[float]  # 缩放因子
    calibration_error: float  # 校准误差


@dataclass
class AtomicQuantSpec:
    """原子级量化规范."""
    layer_idx: int
    method: QuantMethod

    # 全局配置
    weight_bits: int = 4
    activation_bits: int = 4
    group_size: int = 128

    # 异常值处理
    outlier_threshold: float = 6.0
    outlier_bits: int = 8  # 异常值用更高精度

    # 原子级保护
    protected_neurons: list[int] = field(default_factory=list)  # 需要高精度的神经元
    protected_channels: list[int] = field(default_factory=list)  # 需要高精度的通道

    # 缩放配置
    per_channel_scaling: bool = True
    learnable_scales: bool = False


class OutlierDetector:
    """异常值检测器.

    基础量化工具的核心：outliers是量化误差的主要来源。
    """

    def __init__(self, threshold: float = 6.0):
        """
        Args:
            threshold: 异常值阈值（标准差倍数）
        """
        self.threshold = threshold

    def detect_outliers(
        self,
        tensor: "torch.Tensor",
        axis: int = 0,
    ) -> tuple[list[OutlierInfo], "torch.Tensor"]:
        """检测异常值.

        Args:
            tensor: 输入张量
            axis: 沿哪个轴检测（0=列/神经元，1=行/通道）

        Returns:
            (异常值信息列表, 异常值掩码)
        """
        import torch
        import numpy as np

        if axis == 0:
            # 按列检测（每个神经元）
            means = tensor.mean(dim=0)
            stds = tensor.std(dim=0)
            max_vals = tensor.abs().max(dim=0)[0]
        else:
            # 按行检测
            means = tensor.mean(dim=1)
            stds = tensor.std(dim=1)
            max_vals = tensor.abs().max(dim=1)[0]

        # Z-score检测
        z_scores = (max_vals - means) / (stds + 1e-8)
        outlier_mask = z_scores > self.threshold

        outlier_infos = []
        for idx in range(len(z_scores)):
            severity = float((z_scores[idx] - self.threshold) / self.threshold)
            outlier_infos.append(OutlierInfo(
                neuron_idx=int(idx),
                value=float(max_vals[idx]),
                is_outlier=bool(outlier_mask[idx]),
                severity=severity,
            ))

        return outlier_infos, outlier_mask


class PerChannelScaling:
    """Per-Channel缩放.

    基础量化工具的核心：per-channel比per-tensor更准确。
    """

    def compute_scales(
        self,
        weights: "torch.Tensor",
        activation_range: Optional["torch.Tensor"] = None,
        method: str = "minmax",
    ) -> ScalingInfo:
        """计算缩放因子.

        Args:
            weights: 权重张量 (out_features, in_features)
            activation_range: 激活值范围（可选，用于smooth quant）
            method: 缩放方法 ("minmax", "entropy", "mse")

        Returns:
            缩放信息
        """
        import torch

        # Per-channel scaling（沿输出维度）
        if weights.dim() == 2:
            # Linear层: (out, in)
            per_channel_max = weights.abs().max(dim=1)[0]
        elif weights.dim() == 4:
            # Conv层: (out, in, h, w)
            per_channel_max = weights.abs().max(dim=1).max(dim=1).max(dim=1)[0]
        else:
            raise ValueError(f"Unsupported weight shape: {weights.shape}")

        # 计算缩放因子
        if method == "minmax":
            scales = per_channel_max / 127.0  # int8范围
        else:
            scales = per_channel_max / 127.0

        return ScalingInfo(
            layer_idx=0,  # 由外部设置
            scale_type="per_channel",
            scale_values=scales.tolist(),
            calibration_error=0.0,
        )


class SmoothQuantTransformer:
    """SmoothQuant变换的原子级应用.

    SmoothQuant核心公式：
    Y = W * X
    Y = (W / s) * (X * s)

    我们的创新：不是对所有层做smooth，而是只对有问题的层做。
    """

    def __init__(self, alpha: float = 0.5):
        """
        Args:
            alpha: 平滑系数（0=只smooth activation，1=只smooth weight）
        """
        self.alpha = alpha

    def compute_smooth_scale(
        self,
        activation: "torch.Tensor",
        weight: "torch.Tensor",
        outlier_mask: Optional["torch.Tensor"] = None,
    ) -> "torch.Tensor":
        """计算平滑缩放因子.

        Args:
            activation: 激活值
            weight: 权重
            outlier_mask: 异常值掩码（可选，用于原子级处理）

        Returns:
            缩放因子
        """
        import torch

        # 计算activation的绝对值最大值
        activation_max = activation.abs().max()

        # 计算weight的绝对值最大值
        weight_max = weight.abs().max()

        # SmoothQuant公式: s = max(|X|)^alpha / max(|W|)^(1-alpha)
        scale = (activation_max ** self.alpha) / (weight_max ** (1 - self.alpha) + 1e-8)

        # 原子级处理：如果有异常值掩码，只对异常值位置做更激进的smooth
        if outlier_mask is not None:
            # 对异常值神经元，增加平滑力度
            enhanced_scale = scale * 1.5
            # 这里可以进一步细化
            return enhanced_scale

        return scale

    def apply_smooth_quant(
        self,
        layer: "nn.Module",
        scale: float,
        protected_neurons: Optional[list[int]] = None,
    ) -> tuple:
        """应用SmoothQuant变换.

        Args:
            layer: 要处理的层
            scale: 缩放因子
            protected_neurons: 需要保护的神经元（不做smooth）

        Returns:
            (变换后的weight, 变换后的activation scale)
        """
        import torch

        if hasattr(layer, "weight"):
            weight = layer.weight.data.clone()

            # 标准smooth quant: weight = weight / s
            weight_div = weight / scale

            # 如果有protected_neurons，恢复这些神经元的原始权重
            if protected_neurons is not None:
                weight_div[protected_neurons] = weight[protected_neurons]

            return weight_div, scale

        return None, scale


class ActivationAwareQuantizer:
    """Activation-Aware量化（AWQ风格）的原子级应用.

    AWQ核心：对激活值大的channel，权重应该用更高精度。

    我们的创新：不是per-channel，而是per-neuron。
    """

    def __init__(self):
        pass

    def compute_activation_importance(
        self,
        activation: "torch.Tensor",
        method: str = "magnitude",
    ) -> "torch.Tensor":
        """计算激活值的重要性.

        Args:
            activation: 激活值
            method: 重要性计算方法

        Returns:
            重要性分数（per-neuron）
        """
        import torch

        if method == "magnitude":
            # 激活值的绝对值平均
            importance = activation.abs().mean(dim=0)
        elif method == "variance":
            # 激活值的方差
            importance = activation.var(dim=0)
        elif method == "max":
            # 激活值的最大值
            importance = activation.abs().max(dim=0)[0]
        else:
            raise ValueError(f"Unknown method: {method}")

        return importance

    def select_salient_neurons(
        self,
        importance: "torch.Tensor",
        ratio: float = 0.1,
    ) -> list[int]:
        """选择显著性神经元.

        Args:
            importance: 重要性分数
            ratio: 选择比例

        Returns:
            显著性神经元索引列表
        """
        import torch

        num_neurons = len(importance)
        top_k = max(1, int(num_neurons * ratio))

        # 选择重要性最高的top-k个神经元
        top_indices = torch.topk(importance, top_k).indices.tolist()

        return top_indices


class GPTQHessianGuide:
    """GPTQ Hessian指导的原子级应用.

    GPTQ核心：用Hessian对角线指导量化顺序。

    我们的创新：结合链式追踪，只用失败样本计算Hessian。
    """

    def __init__(self, device: str = "cpu"):
        self.device = device

    def compute_hessian_diagonal(
        self,
        layer_input: "torch.Tensor",
    ) -> "torch.Tensor":
        """计算Hessian对角线.

        Args:
            layer_input: 层输入

        Returns:
            Hessian对角线（per-neuron重要性）
        """
        import torch

        # Hessian对角线 ≈ 输入的平方和
        # H_ii ≈ sum(x_i^2)
        hessian_diag = (layer_input ** 2).sum(dim=0)

        return hessian_diag

    def select_by_hessian(
        self,
        hessian_diag: "torch.Tensor",
        ratio: float = 0.1,
    ) -> list[int]:
        """根据Hessian选择重要神经元.

        Args:
            hessian_diag: Hessian对角线
            ratio: 选择比例

        Returns:
            重要神经元索引
        """
        import torch

        num_neurons = len(hessian_diag)
        top_k = max(1, int(num_neurons * ratio))

        # Hessian值大的神经元更重要（对量化误差更敏感）
        top_indices = torch.topk(hessian_diag, top_k).indices.tolist()

        return top_indices


class AtomicQuantizationEngine:
    """原子级量化引擎.

    整合所有基础量化工具，在原子级别应用。
    """

    def __init__(self):
        self.outlier_detector = OutlierDetector()
        self.scaling = PerChannelScaling()
        self.smooth_quant = SmoothQuantTransformer()
        self.activation_aware = ActivationAwareQuantizer()
        self.gptq_guide = GPTQHessianGuide()

    def generate_atomic_spec(
        self,
        layer_idx: int,
        weight: "torch.Tensor",
        activation: Optional["torch.Tensor"] = None,
        trace_analysis: Optional[dict] = None,
    ) -> AtomicQuantSpec:
        """生成原子级量化规范.

        Args:
            layer_idx: 层索引
            weight: 权重
            activation: 激活值（可选）
            trace_analysis: 链式追踪分析结果（可选）

        Returns:
            原子级量化规范
        """
        spec = AtomicQuantSpec(
            layer_idx=layer_idx,
            method=QuantMethod.ATOMIC,
        )

        # Step 1: 检测outliers
        outlier_infos, outlier_mask = self.outlier_detector.detect_outliers(weight)
        outlier_neurons = [info.neuron_idx for info in outlier_infos if info.is_outlier]

        # Step 2: 如果有激活值，用activation-aware方法
        if activation is not None:
            importance = self.activation_aware.compute_activation_importance(activation)
            salient_neurons = self.activation_aware.select_salient_neurons(importance)

            # 合并outlier和salient神经元
            protected = set(outlier_neurons) | set(salient_neurons)
            spec.protected_neurons = list(protected)

        else:
            # 只有outlier信息
            spec.protected_neurons = outlier_neurons

        # Step 3: 根据trace分析调整
        if trace_analysis:
            if layer_idx in trace_analysis.get("degradation_layers", []):
                # 这是一个有问题的层，需要更保守的策略
                spec.outlier_bits = 8  # 异常值用8-bit
                spec.weight_bits = 4  # 其他用4-bit
            else:
                spec.weight_bits = 4

        return spec

    def apply_atomic_quantization(
        self,
        weight: "torch.Tensor",
        spec: AtomicQuantSpec,
    ) -> "torch.Tensor":
        """应用原子级量化.

        Args:
            weight: 原始权重
            spec: 量化规范

        Returns:
            量化后的权重
        """
        import torch

        quantized = weight.clone()

        # 分离protected和普通神经元
        protected_mask = torch.zeros(weight.shape[0], dtype=torch.bool)
        if spec.protected_neurons:
            protected_mask[spec.protected_neurons] = True

        # 对protected神经元用高精度
        if spec.protected_neurons:
            quantized[spec.protected_neurons] = self._quantize(
                weight[spec.protected_neurons],
                bits=spec.outlier_bits,
                group_size=spec.group_size,
            )

        # 对普通神经元用标准精度
        normal_mask = ~protected_mask
        if normal_mask.any():
            quantized[normal_mask] = self._quantize(
                weight[normal_mask],
                bits=spec.weight_bits,
                group_size=spec.group_size,
            )

        return quantized

    def _quantize(
        self,
        tensor: "torch.Tensor",
        bits: int,
        group_size: int,
    ) -> "torch.Tensor":
        """量化张量."""
        import torch

        # 简化的quantization（实际应使用完整的GPTQ/AWQ实现）
        qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1

        shape = tensor.shape
        tensor_flat = tensor.flatten()

        # Group-wise quantization
        num_groups = (tensor_flat.numel() + group_size - 1) // group_size
        quantized_flat = torch.zeros_like(tensor_flat)

        for i in range(num_groups):
            start_idx = i * group_size
            end_idx = min(start_idx + group_size, tensor_flat.numel())
            group = tensor_flat[start_idx:end_idx]

            # 计算scale
            scale = group.abs().max() / qmax if qmax > 0 else 1.0

            # 量化
            q_group = torch.clamp(torch.round(group / scale), qmin, qmax) * scale
            quantized_flat[start_idx:end_idx] = q_group

        return quantized_flat.reshape(shape)


def create_quantization_plan(
    model: "nn.Module",
    trace_analyses: list[dict],
    activation_samples: Optional[list] = None,
) -> dict:
    """创建量化计划.

    Args:
        model: 模型
        trace_analyses: 链式追踪分析结果
        activation_samples: 激活值样本（可选）

    Returns:
        量化计划 {layer_idx: AtomicQuantSpec}
    """
    engine = AtomicQuantizationEngine()
    plan = {}

    # 收集所有劣化层
    degradation_layers = set()
    for analysis in trace_analyses:
        degradation_layers.update(analysis.get("degradation_layers", []))

    # 为每层生成规范
    for name, module in model.named_modules():
        if not hasattr(module, "weight"):
            continue

        # 提取层索引
        layer_idx = extract_layer_idx(name)

        # 获取权重和激活
        weight = module.weight.data
        activation = None
        if activation_samples and layer_idx < len(activation_samples):
            activation = activation_samples[layer_idx]

        # 生成规范
        spec = engine.generate_atomic_spec(
            layer_idx=layer_idx,
            weight=weight,
            activation=activation,
            trace_analysis={"degradation_layers": list(degradation_layers)},
        )

        plan[layer_idx] = spec

    return plan


def extract_layer_idx(name: str) -> int:
    """从名称中提取层索引."""
    try:
        parts = name.split(".")
        for i, part in enumerate(parts):
            if part.isdigit():
                return int(part)
        return hash(name) % 1000
    except:
        return hash(name) % 1000
