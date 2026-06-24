"""原子量化基元 — 神经元/通道级分析工具.

提供 per-neuron 的异常值检测、重要性评分、选择性平滑、
补偿策略识别等原子级操作, 供 AtomicOps 和 AtomicPolicyEngine 使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch


@dataclass
class OutlierMap:
    """Per-neuron 异常值检测结果."""

    mask: torch.BoolTensor       # [out_features] True = outlier
    severity: torch.Tensor       # [out_features] 超出阈值的程度 (0 = 正常)
    threshold: float = 0.0
    outlier_count: int = 0
    outlier_ratio: float = 0.0


@dataclass
class CompensationPlan:
    """Per-neuron 补偿策略."""

    high_bits_indices: list[int] = field(default_factory=list)
    smooth_indices: list[int] = field(default_factory=list)
    outlier_indices: list[int] = field(default_factory=list)
    protect_ratio_actual: float = 0.0


class AtomicPrimitives:
    """神经元/通道级量化分析工具 — 全部 static method, 纯 tensor 运算."""

    @staticmethod
    def detect_outliers(
        weight: torch.Tensor,
        threshold_sigma: float = 3.0,
    ) -> OutlierMap:
        """Per-neuron 异常值检测.

        对每个输出神经元 (weight 的每一行), 检查该行权重值
        是否存在超过 mean ± threshold_sigma * std 的元素。
        severity = 该行最大偏离 / (sigma * std), 越大越难量化。
        """
        import torch

        w = weight.detach().float()
        row_mean = w.mean(dim=1)
        row_std = w.std(dim=1)
        row_std = torch.clamp(row_std, min=1e-8)

        row_absmax = w.abs().max(dim=1).values
        deviation = (row_absmax - row_mean.abs()) / row_std

        mask = deviation > threshold_sigma
        severity = torch.clamp(deviation - threshold_sigma, min=0.0)

        return OutlierMap(
            mask=mask,
            severity=severity,
            threshold=threshold_sigma,
            outlier_count=mask.sum().item(),
            outlier_ratio=mask.float().mean().item(),
        )

    @staticmethod
    def compute_channel_scales(weight: torch.Tensor) -> torch.Tensor:
        """Per-output-channel absmax 缩放因子.

        Returns: Tensor[out_features], 每个输出通道的最大绝对值。
        """
        return weight.detach().float().abs().max(dim=1).values

    @staticmethod
    def compute_neuron_importance(
        weight: torch.Tensor,
        hessian_diag: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Per-neuron 重要性评分.

        有 hessian_diag 时: importance = l2_norm * hessian_contribution
        无 hessian_diag 时: importance = l2_norm + outlier_contribution

        Returns: Tensor[out_features], 归一化到 [0, 1]。
        """
        import torch

        w = weight.detach().float()
        l2_per_neuron = w.norm(dim=1)

        if hessian_diag is not None:
            h = hessian_diag.detach().float()
            if h.shape[0] == w.shape[1]:
                hessian_contrib = (w.abs() * h.unsqueeze(0)).sum(dim=1)
            else:
                hessian_contrib = l2_per_neuron
            importance = l2_per_neuron * hessian_contrib
        else:
            row_std = w.std(dim=1)
            row_std = torch.clamp(row_std, min=1e-8)
            row_absmax = w.abs().max(dim=1).values
            outlier_contrib = row_absmax / row_std
            importance = l2_per_neuron + outlier_contrib

        max_imp = importance.max()
        if max_imp > 0:
            importance = importance / max_imp
        return importance

    @staticmethod
    def selective_smooth(
        weight: torch.Tensor,
        act_scales: torch.Tensor,
        alpha: float = 0.5,
        target_mask: torch.BoolTensor = None,
    ) -> torch.Tensor:
        """选择性 SmoothQuant — 仅对 target_mask=True 的神经元做平滑.

        数学: w[:, j] *= s[j] (仅对 target_mask[j]=True 的 j)
        其中 s[j] = act_scale[j]^alpha / w_scale[j]^(1-alpha)
        """
        import torch

        w = weight.detach().clone().float()
        act = act_scales.detach().float()

        w_scale = w.abs().max(dim=0).values
        w_scale = torch.clamp(w_scale, min=1e-8)
        smooth = (act.pow(alpha) / w_scale.pow(1 - alpha)).clamp(min=1e-5)

        if target_mask is not None:
            mask = target_mask.to(smooth.device)
            smooth = torch.where(mask, smooth, torch.ones_like(smooth))

        return w * smooth.unsqueeze(0)

    @staticmethod
    def identify_compensation_neurons(
        importance: torch.Tensor,
        outlier_map: OutlierMap,
        protect_ratio: float = 0.05,
    ) -> CompensationPlan:
        """综合重要性和异常值信息, 确定需要补偿的神经元.

        选择策略:
        1. Top protect_ratio% 重要神经元 → high_bits
        2. 异常值神经元 → outlier protection (可能与 1 重叠)
        3. 异常值 + 非高重要性 → selective smooth 候选
        """
        import torch

        n = importance.shape[0]
        k = max(1, int(n * protect_ratio))

        _, top_indices = importance.topk(k)
        high_bits_set = set(top_indices.tolist())

        outlier_set = set(outlier_map.mask.nonzero(as_tuple=True)[0].tolist())

        smooth_set = outlier_set - high_bits_set

        all_protected = high_bits_set | outlier_set

        return CompensationPlan(
            high_bits_indices=sorted(high_bits_set),
            smooth_indices=sorted(smooth_set),
            outlier_indices=sorted(outlier_set),
            protect_ratio_actual=len(all_protected) / n if n > 0 else 0.0,
        )
