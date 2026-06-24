"""QuantOps — 原子级量化算子库.

提供细粒度的、可组合的量化操作：
- Token 级量化：根据 token 重要性分配不同精度
- Channel 级量化：根据通道重要性分配不同精度
- Neuron 级量化：根据神经元敏感度分配不同精度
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
class QuantResult:
    """量化结果."""
    quantized_weights: any  # torch.Tensor or np.ndarray
    metadata: dict

    def get_compression_ratio(self) -> float:
        """计算压缩比."""
        orig_bits = self.metadata.get("original_bits", 16)
        avg_bits = self.metadata.get("avg_bits", orig_bits)
        return orig_bits / avg_bits if avg_bits > 0 else 1.0


class QuantOps:
    """原子级量化算子库.

    设计理念：
    - 每个操作是独立的、可组合的
    - 输入是重要性分布，输出是量化结果
    - 可以在 token/channel/neuron 级别操作
    """

    @staticmethod
    def quantize_tokens(
        weights,
        important_tokens: set[int],
        bits: int = 4,
        high_bits: int = 8,
        importance_scores: Optional[dict[int, float]] = None,
    ) -> QuantResult:
        """Token 级量化：重要 token 使用高精度.

        Args:
            weights: 形状为 [vocab_size, hidden] 的权重矩阵
            important_tokens: 重要 token 的 ID 集合
            bits: 普通 token 的量化位数
            high_bits: 重要 token 的量化位数
            importance_scores: token_id -> importance 分数 (0-1)

        Returns:
            QuantResult with quantized weights
        """
        try:
            import torch
            import numpy as np
        except ImportError:
            logger.warning("torch/numpy not available, returning original")
            return QuantResult(quantized_weights=weights, metadata={"avg_bits": 16})

        if isinstance(weights, np.ndarray):
            weights_torch = torch.from_numpy(weights)
        else:
            weights_torch = weights

        vocab_size, hidden_size = weights_torch.shape

        # 默认重要性：重要 token=1，其他=0.5
        if importance_scores is None:
            importance_scores = {tid: 1.0 for tid in important_tokens}
            for i in range(vocab_size):
                if i not in importance_scores:
                    importance_scores[i] = 0.5

        # 根据重要性分配精度
        quantized = weights_torch.clone()
        total_bits = 0

        for token_id in range(vocab_size):
            imp = importance_scores.get(token_id, 0.5)
            token_bits = high_bits if imp > 0.8 else bits

            # 量化这一行
            row = weights_torch[token_id]
            quantized[token_id] = QuantOps._quantize_vector(row, token_bits)
            total_bits += token_bits

        avg_bits = total_bits / vocab_size

        return QuantResult(
            quantized_weights=quantized.numpy() if isinstance(weights, np.ndarray) else quantized,
            metadata={
                "original_bits": 16,
                "avg_bits": avg_bits,
                "important_count": len(important_tokens),
            },
        )

    @staticmethod
    def quantize_channels(
        weights,
        channel_importance,
        bits: int = 4,
        high_bits: int = 8,
        importance_threshold: float = 0.7,
    ) -> QuantResult:
        """Channel 级量化：根据重要性分配不同精度.

        Args:
            weights: 形状为 [out_channels, in_channels] 的权重矩阵
            channel_importance: 形状为 [out_channels] 的重要性分数
            bits: 普通 channel 的量化位数
            high_bits: 重要 channel 的量化位数
            importance_threshold: 高精度的阈值

        Returns:
            QuantResult with quantized weights
        """
        try:
            import torch
            import numpy as np
        except ImportError:
            return QuantResult(quantized_weights=weights, metadata={"avg_bits": 16})

        if isinstance(weights, np.ndarray):
            weights_torch = torch.from_numpy(weights)
            channel_importance = torch.from_numpy(channel_importance) if isinstance(channel_importance, np.ndarray) else channel_importance
        else:
            weights_torch = weights

        out_channels = weights_torch.shape[0]
        quantized = weights_torch.clone()
        total_bits = 0

        for ch in range(out_channels):
            imp = channel_importance[ch] if ch < len(channel_importance) else 0.5
            ch_bits = high_bits if imp > importance_threshold else bits

            quantized[ch] = QuantOps._quantize_vector(weights_torch[ch], ch_bits)
            total_bits += ch_bits

        avg_bits = total_bits / out_channels

        return QuantResult(
            quantized_weights=quantized.numpy() if isinstance(weights, np.ndarray) else quantized,
            metadata={
                "original_bits": 16,
                "avg_bits": avg_bits,
                "high_channels": (channel_importance > importance_threshold).sum().item() if hasattr(channel_importance, "sum") else 0,
            },
        )

    @staticmethod
    def quantize_neurons(
        weights,
        neuron_sensitivity,
        bits: int = 4,
        high_bits: int = 8,
        sensitivity_threshold: float = 0.7,
    ) -> QuantResult:
        """Neuron 级量化：根据敏感度分配不同精度.

        Args:
            weights: 形状为 [hidden, hidden] 或 [out_features, in_features]
            neuron_sensitivity: 形状匹配一个维度的重要性分数
            bits: 普通 neuron 的量化位数
            high_bits: 重要 neuron 的量化位数
            sensitivity_threshold: 高精度的阈值

        Returns:
            QuantResult with quantized weights
        """
        try:
            import torch
            import numpy as np
        except ImportError:
            return QuantResult(quantized_weights=weights, metadata={"avg_bits": 16})

        if isinstance(weights, np.ndarray):
            weights_torch = torch.from_numpy(weights)
            neuron_sensitivity = torch.from_numpy(neuron_sensitivity) if isinstance(neuron_sensitivity, np.ndarray) else neuron_sensitivity
        else:
            weights_torch = weights

        quantized = weights_torch.clone()

        # 假设按第一个维度（输出神经元）量化
        num_neurons = weights_torch.shape[0]
        total_bits = 0

        for neuron_idx in range(num_neurons):
            sens = neuron_sensitivity[neuron_idx] if neuron_idx < len(neuron_sensitivity) else 0.5
            neuron_bits = high_bits if sens > sensitivity_threshold else bits

            quantized[neuron_idx] = QuantOps._quantize_vector(weights_torch[neuron_idx], neuron_bits)
            total_bits += neuron_bits

        avg_bits = total_bits / num_neurons

        return QuantResult(
            quantized_weights=quantized.numpy() if isinstance(weights, np.ndarray) else quantized,
            metadata={
                "original_bits": 16,
                "avg_bits": avg_bits,
                "high_neurons": (neuron_sensitivity > sensitivity_threshold).sum().item() if hasattr(neuron_sensitivity, "sum") else 0,
            },
        )

    @staticmethod
    def _quantize_vector(vec, bits: int):
        """量化一个向量."""
        import torch

        qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1

        # 对称量化（更简单）
        max_val = vec.abs().max()
        if max_val == 0:
            return vec

        scale = max_val / qmax
        quantized = torch.clamp(torch.round(vec / scale), qmin, qmax)
        return quantized * scale

    @staticmethod
    def dynamic_quantize(
        weights,
        group_size: int = 128,
        bits: int = 4,
    ) -> QuantResult:
        """动态分组量化：根据每组的重要性调整精度.

        Args:
            weights: 权重矩阵
            group_size: 分组大小
            bits: 基础位数

        Returns:
            QuantResult with grouped quantization
        """
        try:
            import torch
        except ImportError:
            return QuantResult(quantized_weights=weights, metadata={"avg_bits": 16})

        if isinstance(weights, torch.Tensor):
            weights_torch = weights
        else:
            import numpy as np
            weights_torch = torch.from_numpy(weights)

        flat = weights_torch.flatten()
        num_groups = (len(flat) + group_size - 1) // group_size

        quantized = flat.clone()

        # 计算每组的重要性（用方差或幅度）
        for i in range(num_groups):
            start = i * group_size
            end = min(start + group_size, len(flat))
            group = flat[start:end]

            # 重要性 = 幅度方差
            importance = group.var().item()

            # 高方差组用更高精度
            group_bits = bits + 2 if importance > 0.1 else bits

            qmin = -(2 ** (group_bits - 1))
            qmax = 2 ** (group_bits - 1) - 1
            max_val = group.abs().max()
            scale = max_val / qmax if max_val > 0 else 1.0

            quantized[start:end] = torch.clamp(
                torch.round(group / scale), qmin, qmax
            ) * scale

        result = quantized.reshape(weights_torch.shape)
        return QuantResult(
            quantized_weights=result.numpy() if not isinstance(weights, torch.Tensor) else result,
            metadata={"original_bits": 16, "avg_bits": bits},
        )
