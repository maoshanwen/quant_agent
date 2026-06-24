"""跳变检测指标体系 - 针对Qwen3-14B优化.

核心改进：
1. 更严谨的跳变判断指标
2. 支持大模型（Qwen3-14B）的内存优化
3. 可配置的跳变阈值
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

logger = logging.getLogger(__name__)


class JumpCriterion(Enum):
    """跳变判断标准."""
    GRADIENT_Z_SCORE = "gradient_z_score"      # 梯度Z-score
    SIMILARITY_DROP = "similarity_drop"       # 相似度下降
    GRADIENT_RATIO = "gradient_ratio"         # 梯度倍数
    KL_DIVERGENCE = "kl_divergence"           # KL散度


@dataclass
class JumpThresholds:
    """跳变判断阈值配置."""
    gradient_z_score: float = 2.0         # Z-score阈值
    similarity_drop: float = 0.1          # 相似度下降阈值（10%）
    gradient_ratio: float = 3.0           # 梯度倍数阈值
    kl_divergence: float = 0.5             # KL散度阈值

    # 跳变确认条件（满足几个条件才确认跳变）
    min_criteria: int = 1                 # 至少满足1个条件

    def __post_init__(self):
        """验证阈值配置."""
        assert 0 < self.gradient_z_score < 10, "gradient_z_score应在(0, 10)范围内"
        assert 0 < self.similarity_drop < 1, "similarity_drop应在(0, 1)范围内"
        assert 1 < self.gradient_ratio < 100, "gradient_ratio应在(1, 100)范围内"


@dataclass
class JumpIndicators:
    """跳变判断指标."""
    # 误差梯度指标
    error_gradient: float = 0.0              # 当前层误差相对于前一层的变化
    gradient_z_score: float = 0.0            # 梯度Z-score
    gradient_ratio: float = 0.0              # 梯度相对于平均梯度的倍数

    # 相似度指标
    cosine_similarity: float = 1.0          # 当前层输出与FP16的余弦相似度
    similarity_drop: float = 0.0             # 相似度下降幅度
    similarity_drop_rate: float = 0.0        # 相似度下降率

    # 分布指标
    kl_divergence: float = 0.0              # 激活值分布KL散度
    outlier_ratio_change: float = 0.0        # 异常值比例变化

    # 综合判断
    is_jump: bool = False                    # 是否跳变
    jump_magnitude: float = 0.0              # 跳变幅度（0-1）
    jump_confidence: float = 0.0             # 跳变置信度（0-1）

    # 满足的条件
    satisfied_criteria: list[JumpCriterion] = field(default_factory=list)

    def __str__(self) -> str:
        """字符串表示."""
        if not self.is_jump:
            return f"无跳变 (相似度={self.cosine_similarity:.3f})"

        criteria_str = ", ".join([c.value for c in self.satisfied_criteria])
        return (
            f"跳变! (幅度={self.jump_magnitude:.2f}, 置信度={self.jump_confidence:.2f}, "
            f"满足条件: {criteria_str})"
        )


@dataclass
class LayerMetrics:
    """单层指标（用于跳变检测）."""
    layer_idx: int
    layer_name: str

    # 输出指标
    cosine_similarity: float = 1.0          # 与FP16的余弦相似度
    euclidean_distance: float = 0.0         # 欧氏距离

    # 分布指标
    activation_mean: float = 0.0
    activation_std: float = 0.0
    kl_divergence: float = 0.0              # KL散度

    # 异常值指标
    outlier_ratio: float = 0.0               # 异常值比例
    outlier_magnitude_loss: float = 0.0     # 异常值幅度损失


class JumpDetector:
    """跳变检测器.

    核心功能：
    1. 收集各层指标
    2. 计算误差梯度
    3. 判断是否跳变
    """

    def __init__(
        self,
        thresholds: Optional[JumpThresholds] = None,
        outlier_threshold: float = 6.0,       # 异常值检测阈值（标准差倍数）
    ):
        """
        Args:
            thresholds: 跳变判断阈值
            outlier_threshold: 异常值检测阈值
        """
        self.thresholds = thresholds or JumpThresholds()
        self.outlier_threshold = outlier_threshold

        # 存储历史数据
        self.layer_metrics: list[LayerMetrics] = []
        self.all_gradients: list[float] = []

    def compute_layer_metrics(
        self,
        layer_idx: int,
        layer_name: str,
        fp_activation: torch.Tensor,
        quant_activation: torch.Tensor,
    ) -> LayerMetrics:
        """计算单层指标.

        Args:
            layer_idx: 层索引
            layer_name: 层名称
            fp_activation: FP16模型的激活值
            quant_activation: 量化模型的激活值

        Returns:
            单层指标
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required")

        # Flatten
        fp_flat = fp_activation.detach().flatten()
        quant_flat = quant_activation.detach().flatten()

        # 1. 相似度指标
        cosine_sim = float((fp_flat * quant_flat).sum() / (
            torch.norm(fp_flat) * torch.norm(quant_flat) + 1e-8
        ))
        euclidean_dist = float(torch.norm(fp_flat - quant_flat))

        # 2. 分布指标
        fp_mean = fp_flat.mean().item()
        fp_std = fp_flat.std().item()
        quant_mean = quant_flat.mean().item()
        quant_std = quant_flat.std().item()

        # KL散度
        kl_div = self._compute_kl_divergence(fp_flat, quant_flat)

        # 3. 异常值指标
        outlier_ratio = self._compute_outlier_ratio(fp_flat)
        outlier_loss = self._compute_outlier_magnitude_loss(fp_flat, quant_flat)

        metrics = LayerMetrics(
            layer_idx=layer_idx,
            layer_name=layer_name,
            cosine_similarity=cosine_sim,
            euclidean_distance=euclidean_dist,
            activation_mean=fp_mean,
            activation_std=fp_std,
            kl_divergence=kl_div,
            outlier_ratio=outlier_ratio,
            outlier_magnitude_loss=outlier_loss,
        )

        return metrics

    def detect_jump(
        self,
        curr_metrics: LayerMetrics,
        prev_metrics: Optional[LayerMetrics] = None,
    ) -> JumpIndicators:
        """检测当前层是否跳变.

        Args:
            curr_metrics: 当前层指标
            prev_metrics: 前一层指标

        Returns:
            跳变检测结果
        """
        # 1. 计算误差梯度
        curr_error = 1.0 - float(curr_metrics.cosine_similarity)
        prev_error = 1.0 - float(prev_metrics.cosine_similarity) if prev_metrics else curr_error
        error_gradient = float(curr_error - prev_error)

        # 记录梯度
        self.all_gradients.append(error_gradient)

        # 2. 计算梯度统计量
        gradient_z_score = 0.0
        gradient_ratio = 0.0

        if len(self.all_gradients) > 2:
            mean_grad = np.mean(self.all_gradients)
            std_grad = np.std(self.all_gradients)

            if std_grad > 1e-8:
                gradient_z_score = abs(error_gradient - mean_grad) / std_grad

            if abs(mean_grad) > 1e-8:
                gradient_ratio = abs(error_gradient) / abs(mean_grad)

        # 3. 计算相似度下降
        similarity_drop = 0.0
        similarity_drop_rate = 0.0

        if prev_metrics:
            similarity_drop = prev_metrics.cosine_similarity - curr_metrics.cosine_similarity
            similarity_drop_rate = similarity_drop / (prev_metrics.cosine_similarity + 1e-8)

        # 4. 判断满足哪些条件
        satisfied_criteria = []

        if gradient_z_score > self.thresholds.gradient_z_score:
            satisfied_criteria.append(JumpCriterion.GRADIENT_Z_SCORE)

        if similarity_drop > self.thresholds.similarity_drop:
            satisfied_criteria.append(JumpCriterion.SIMILARITY_DROP)

        if gradient_ratio > self.thresholds.gradient_ratio:
            satisfied_criteria.append(JumpCriterion.GRADIENT_RATIO)

        if curr_metrics.kl_divergence > self.thresholds.kl_divergence:
            satisfied_criteria.append(JumpCriterion.KL_DIVERGENCE)

        # 5. 综合判断
        is_jump = len(satisfied_criteria) >= self.thresholds.min_criteria

        # 6. 计算跳变幅度（归一化）
        jump_magnitude = min(abs(gradient_z_score) / 5.0, 1.0)

        # 7. 计算置信度
        confidence = 0.0
        if JumpCriterion.GRADIENT_Z_SCORE in satisfied_criteria:
            confidence += min(abs(gradient_z_score) / 4.0, 0.4)
        if JumpCriterion.SIMILARITY_DROP in satisfied_criteria:
            confidence += 0.3
        if JumpCriterion.GRADIENT_RATIO in satisfied_criteria:
            confidence += min(gradient_ratio / 10.0, 0.2)
        if JumpCriterion.KL_DIVERGENCE in satisfied_criteria:
            confidence += 0.1

        return JumpIndicators(
            error_gradient=error_gradient,
            gradient_z_score=gradient_z_score,
            gradient_ratio=gradient_ratio,
            cosine_similarity=curr_metrics.cosine_similarity,
            similarity_drop=similarity_drop,
            similarity_drop_rate=similarity_drop_rate,
            kl_divergence=curr_metrics.kl_divergence,
            is_jump=is_jump,
            jump_magnitude=jump_magnitude,
            jump_confidence=min(confidence, 1.0),
            satisfied_criteria=satisfied_criteria,
        )

    def _compute_kl_divergence(
        self,
        p: torch.Tensor,
        q: torch.Tensor,
        bins: int = 50,
    ) -> float:
        """计算KL散度."""
        if not NUMPY_AVAILABLE:
            return 0.0

        # 转为numpy
        p_np = p.detach().cpu().numpy()
        q_np = q.detach().cpu().numpy()

        # 计算直方图
        p_hist, _ = np.histogram(p_np, bins=bins, density=True)
        q_hist, _ = np.histogram(q_np, bins=bins, density=True)

        # 避免除零
        p_hist = np.clip(p_hist, 1e-8, None)
        q_hist = np.clip(q_hist, 1e-8, None)

        # KL散度
        kl = np.sum(p_hist * np.log(p_hist / q_hist))

        return float(kl)

    def _compute_outlier_ratio(self, tensor: torch.Tensor) -> float:
        """计算异常值比例."""
        mean = tensor.mean().item()
        std = tensor.std().item()
        threshold = mean + self.outlier_threshold * std

        outliers = (tensor.abs() > threshold).float()
        return (outliers.sum() / outliers.numel()).item()

    def _compute_outlier_magnitude_loss(
        self,
        fp_tensor: torch.Tensor,
        quant_tensor: torch.Tensor,
    ) -> float:
        """计算异常值幅度损失."""
        mean = fp_tensor.mean().item()
        std = fp_tensor.std().item()
        threshold = mean + self.outlier_threshold * std

        outlier_mask = fp_tensor.abs() > threshold

        if outlier_mask.sum() == 0:
            return 0.0

        fp_outliers = fp_tensor[outlier_mask]
        quant_outliers = quant_tensor[outlier_mask]

        return (fp_outliers - quant_outliers).abs().mean().item()

    def reset(self):
        """重置检测器状态."""
        self.layer_metrics = []
        self.all_gradients = []


class Qwen14BJumpDetector:
    """针对Qwen3-14B优化的跳变检测器.

    优化点：
    1. 内存效率：逐层处理，避免存储所有激活值
    2. 计算效率：只计算必要指标
    3. 精度优化：针对14B模型的特性调整阈值
    """

    def __init__(
        self,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        """
        Args:
            device: 运行设备
            dtype: 数据类型
        """
        self.device = device
        self.dtype = dtype

        # 针对Qwen3-14B优化的阈值
        self.thresholds = JumpThresholds(
            gradient_z_score=2.5,       # 14B模型梯度变化更敏感
            similarity_drop=0.08,        # 相似度阈值略低
            gradient_ratio=2.5,          # 梯度倍数阈值略低
            kl_divergence=0.6,
            min_criteria=1,              # 至少满足1个条件
        )

        self.detector = JumpDetector(
            thresholds=self.thresholds,
            outlier_threshold=6.0,
        )

    def trace_and_detect(
        self,
        model_fp: torch.nn.Module,
        model_quant: torch.nn.Module,
        input_data: dict,
        layer_indices: Optional[list[int]] = None,
    ) -> dict:
        """追踪并检测跳变.

        Args:
            model_fp: FP16模型
            model_quant: 量化模型
            input_data: 输入数据
            layer_indices: 要检测的层索引（None=全部）

        Returns:
            检测结果 {layer_idx: JumpIndicators}
        """
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required")

        results = {}
        prev_metrics = None

        # 注册hooks收集激活值
        fp_activations = {}
        quant_activations = {}

        def make_fp_hook(layer_idx):
            def hook(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                fp_activations[layer_idx] = out.detach().clone()
            return hook

        def make_quant_hook(layer_idx):
            def hook(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                quant_activations[layer_idx] = out.detach().clone()
            return hook

        # 注册hooks
        hooks_fp = []
        hooks_quant = []

        for name, module in model_fp.named_modules():
            if "layers" in name and "self_attn" in name:
                # 提取层索引
                try:
                    parts = name.split(".")
                    layer_idx = int(parts[parts.index("layers") + 1])

                    if layer_indices is None or layer_idx in layer_indices:
                        hooks_fp.append(module.register_forward_hook(make_fp_hook(layer_idx)))
                except (ValueError, IndexError):
                    continue

        for name, module in model_quant.named_modules():
            if "layers" in name and "self_attn" in name:
                try:
                    parts = name.split(".")
                    layer_idx = int(parts[parts.index("layers") + 1])

                    if layer_indices is None or layer_idx in layer_indices:
                        hooks_quant.append(module.register_forward_hook(make_quant_hook(layer_idx)))
                except (ValueError, IndexError):
                    continue

        try:
            # 前向传播
            model_fp.eval()
            model_quant.eval()

            with torch.no_grad():
                _ = model_fp(**input_data)
                _ = model_quant(**input_data)

            # 逐层检测跳变
            for layer_idx in sorted(fp_activations.keys()):
                if layer_idx not in quant_activations:
                    continue

                # 计算当前层指标
                curr_metrics = self.detector.compute_layer_metrics(
                    layer_idx=layer_idx,
                    layer_name=f"model.layers.{layer_idx}",
                    fp_activation=fp_activations[layer_idx],
                    quant_activation=quant_activations[layer_idx],
                )

                # 检测跳变
                jump_indicators = self.detector.detect_jump(curr_metrics, prev_metrics)

                results[layer_idx] = jump_indicators

                prev_metrics = curr_metrics

                # 释放内存
                del fp_activations[layer_idx]
                del quant_activations[layer_idx]

        finally:
            for h in hooks_fp:
                h.remove()
            for h in hooks_quant:
                h.remove()

        return results


def print_jump_results(results: dict[int, JumpIndicators]):
    """打印跳变检测结果."""
    print("\n" + "=" * 80)
    print("跳变检测结果")
    print("=" * 80)

    jumps = {idx: ind for idx, ind in results.items() if ind.is_jump}

    print(f"\n总层数: {len(results)}")
    print(f"跳变层数: {len(jumps)}")
    print(f"跳变比例: {len(jumps) / len(results) * 100:.1f}%")

    if jumps:
        print(f"\n跳变层详情:")
        print(f"{'层':>4} | {'相似度':>8} | {'梯度':>8} | {'Z-score':>8} | {'置信度':>8} | {'满足条件'}")
        print("-" * 80)

        for idx in sorted(jumps.keys()):
            ind = jumps[idx]
            criteria = ", ".join([c.value for c in ind.satisfied_criteria])

            print(
                f"{idx:4d} | {ind.cosine_similarity:8.3f} | "
                f"{ind.error_gradient:8.4f} | {ind.gradient_z_score:8.2f} | "
                f"{ind.jump_confidence:8.2f} | {criteria}"
            )

    print("=" * 80)


# 预设配置
QWEN14B_PRESETS = {
    "strict": JumpThresholds(
        gradient_z_score=2.0,
        similarity_drop=0.05,
        gradient_ratio=2.0,
        kl_divergence=0.4,
        min_criteria=1,
    ),
    "balanced": JumpThresholds(
        gradient_z_score=2.5,
        similarity_drop=0.08,
        gradient_ratio=2.5,
        kl_divergence=0.6,
        min_criteria=1,
    ),
    "relaxed": JumpThresholds(
        gradient_z_score=3.0,
        similarity_drop=0.1,
        gradient_ratio=3.0,
        kl_divergence=0.8,
        min_criteria=2,
    ),
}
