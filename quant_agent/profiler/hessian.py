"""Hessian 累积数学核心 — 从 llm-compressor GPTQ 实现参考.

提供增量 Hessian 累积, 用于:
1. 作为 HessianObserver 的后端, 提取 trace 作敏感度信号
2. 未来直接用于 GPTQ 量化的权重更新

关键设计 (来自 llm-compressor gptq_quantize.py):
- float32 精度避免半精度溢出
- sqrt(2) 缩放因子 (Fisher information 归一化)
- dampening 保证数值稳定性
- 支持 CPU offload (16GB Mac Metal 约束)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _precision():
    import torch
    return torch.float32


def make_empty_hessian(num_columns: int, device="cpu"):
    import torch
    return torch.zeros(
        (num_columns, num_columns),
        dtype=torch.float32,
        device=device,
    )


def accumulate_hessian(
    inp: torch.Tensor,
    H: torch.Tensor,
    num_samples: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """增量累积 Hessian: H += sqrt(2) * x @ x^T.

    inp: [batch*seq, hidden_dim] — Linear 层的输入激活
    H:   [hidden_dim, hidden_dim] — 累积的 Hessian
    num_samples: 已累积的样本数
    """
    import torch

    if inp.dim() == 1:
        inp = inp.unsqueeze(0)

    n_new = inp.shape[0]
    inp = inp.to(dtype=torch.float32, device=H.device)
    inp = math.sqrt(2) * inp

    H.add_(inp.t() @ inp)
    num_samples = num_samples + n_new

    return H, num_samples


def finalize_hessian(
    H: torch.Tensor,
    num_samples: torch.Tensor,
    damp_percent: float = 0.01,
) -> torch.Tensor:
    """归一化并添加 dampening.

    用于 GPTQ 权重量化前的 Hessian 预处理:
    1. H /= (2 * num_samples) 归一化
    2. H[diag] += damp_percent * mean(diag(H)) 数值稳定
    """
    import torch

    H = H / (2 * num_samples)
    diag = torch.diag(H)
    damp = damp_percent * diag.mean()
    H[range(H.shape[0]), range(H.shape[0])] += damp
    return H


def extract_hessian_trace(H: torch.Tensor, num_samples: torch.Tensor) -> float:
    """从 Hessian 提取 trace (对角线之和) 作为敏感度信号.

    trace(H) 大 → 该层参数对 loss 影响大 → 量化敏感。
    """
    n = num_samples.item() if isinstance(num_samples, torch.Tensor) else num_samples
    if n == 0:
        return 0.0
    normalized = H / (2 * n)
    return normalized.diag().sum().item()


def extract_hessian_diag_variance(H: torch.Tensor) -> float:
    """Hessian 对角线方差 — 高方差 = 不同权重敏感度差异大."""
    diag = H.diag()
    if diag.numel() == 0:
        return 0.0
    return diag.var().item()
