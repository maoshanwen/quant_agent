"""ChannelOps — 通道级量化操作.

专门处理 Transformer 中 attention heads 和 FFN channels 的量化。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ChannelMetrics:
    """通道级指标."""
    snr: float  # 信噪比
    importance: float  # 重要性分数
    variance: float  # 方差

    def recommended_bits(self, base_bits: int = 4, high_bits: int = 8) -> int:
        """根据指标推荐量化位数."""
        if self.snr > 20 and self.importance > 0.8:
            return high_bits
        elif self.snr > 15 or self.importance > 0.6:
            return max(base_bits, 6)
        else:
            return base_bits


def compute_channel_snr(weights) -> list[float]:
    """计算每个通道的信噪比.

    SNR = 10 * log10(signal_power / noise_power)
    这里简化为：SNR = variance / max_abs
    """
    try:
        import numpy as np
    except ImportError:
        logger.warning("numpy not available")
        return []

    if isinstance(weights, list):
        weights = np.array(weights)

    # 假设 weights 形状为 [num_channels, ...]
    num_channels = weights.shape[0]
    snr_list = []

    for ch in range(num_channels):
        channel_data = weights[ch]
        signal_power = float(np.var(channel_data))
        noise_floor = float(np.abs(channel_data).max()) + 1e-8

        # 简化的 SNR 计算
        snr = signal_power / noise_floor if noise_floor > 0 else 0
        snr_list.append(snr)

    return snr_list


def compute_channel_importance(
    weights,
    hessian_diag: Optional[list] = None,
) -> list[float]:
    """计算每个通道的重要性.

    基于：
    1. L2 范数
    2. Hessian 对角线（如果有）
    """
    try:
        import numpy as np
    except ImportError:
        logger.warning("numpy not available")
        return []

    if isinstance(weights, list):
        weights = np.array(weights)

    num_channels = weights.shape[0]
    importance = []

    for ch in range(num_channels):
        channel_data = weights[ch]

        # L2 范数
        l2_importance = float(np.linalg.norm(channel_data))

        # 如果有 Hessian，结合 Fisher 信息
        if hessian_diag and ch < len(hessian_diag):
            fisher = hessian_diag[ch]
            combined = l2_importance * (1 + fisher)
            importance.append(combined)
        else:
            importance.append(l2_importance)

    # 归一化
    max_imp = max(importance) if importance else 1
    if max_imp > 0:
        importance = [imp / max_imp for imp in importance]

    return importance


def quantize_by_channel(
    weights,
    channel_metrics: list[ChannelMetrics],
    base_bits: int = 4,
    high_bits: int = 8,
) -> tuple:
    """根据通道指标进行混合精度量化.

    Returns:
        (quantized_weights, metadata)
    """
    try:
        import torch
    except ImportError:
        return weights, {"avg_bits": base_bits}

    if isinstance(weights, list):
        weights = torch.tensor(weights, dtype=torch.float32)

    num_channels = weights.shape[0]
    quantized = weights.clone()
    total_bits = 0

    for ch in range(num_channels):
        if ch < len(channel_metrics):
            bits = channel_metrics[ch].recommended_bits(base_bits, high_bits)
        else:
            bits = base_bits

        # 量化该通道
        quantized[ch] = _quantize_channel(weights[ch], bits)
        total_bits += bits

    avg_bits = total_bits / num_channels

    return quantized, {
        "avg_bits": avg_bits,
        "base_bits": base_bits,
        "high_bits": high_bits,
        "high_channels": sum(1 for m in channel_metrics if m.recommended_bits() > base_bits),
    }


def _quantize_channel(channel_data, bits: int):
    """量化单个通道."""
    import torch

    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    max_val = channel_data.abs().max()
    if max_val == 0:
        return channel_data

    scale = max_val / qmax
    quantized = torch.clamp(torch.round(channel_data / scale), qmin, qmax)
    return quantized * scale


def analyze_attention_heads(
    q_proj,
    k_proj,
    v_proj,
    o_proj,
) -> dict[int, ChannelMetrics]:
    """分析 attention head 的重要性.

    Transformer 的每个 attention head 由 q/k/v/o 的一部分组成。
    """
    try:
        import torch
        import numpy as np
    except ImportError:
        return {}

    # 假设 num_heads 可以从维度推导
    head_dim = 128  # 默认，实际应从配置获取
    num_heads = q_proj.shape[0] // head_dim

    head_metrics = {}

    for head_idx in range(num_heads):
        start = head_idx * head_dim
        end = start + head_dim

        # 提取该 head 的 q/k/v 权重
        q_head = q_proj[start:end]
        k_head = k_proj[start:end]
        v_head = v_proj[start:end]

        # 计算该 head 的综合重要性
        q_importance = float(torch.norm(q_head))
        k_importance = float(torch.norm(k_head))
        v_importance = float(torch.norm(v_head))

        combined_importance = (q_importance + k_importance + v_importance) / 3

        # 计算方差
        q_var = float(torch.var(q_head))
        k_var = float(torch.var(k_head))
        v_var = float(torch.var(v_head))
        combined_var = (q_var + k_var + v_var) / 3

        # 简化的 SNR
        snr = combined_var / (combined_importance + 1e-8)

        head_metrics[head_idx] = ChannelMetrics(
            snr=snr,
            importance=combined_importance,
            variance=combined_var,
        )

    return head_metrics
