"""Hadamard 正交旋转 — 消除权重列离群值以降低量化误差.

Per-module offline rotation:
  1. W' = W @ H^T       (旋转: 分散离群列)
  2. Q(W')               (标准 4-bit RTN)
  3. W_approx = deq(Q(W')) @ H  (反旋转: 恢复原始空间)

H 是 block-diagonal Hadamard + 随机符号翻转，满足 H @ H^T = I。
非 2^k 维度自动分块: 5120 → 5×1024, 17408 → 34×512。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _largest_power_of_2_factor(n: int) -> int:
    """找 n 的最大 2^k 因子."""
    if n == 0:
        return 0
    k = n
    while k > 1:
        if k & (k - 1) == 0:
            return k
        k >>= 1
    return 1


def _hadamard_base(n: int) -> "torch.Tensor":
    """递归构造 n×n 归一化 Hadamard 矩阵 (n 必须是 2 的幂)."""
    import torch
    import math

    if n == 1:
        return torch.ones(1, 1)

    half = _hadamard_base(n // 2)
    top = torch.cat([half, half], dim=1)
    bot = torch.cat([half, -half], dim=1)
    return torch.cat([top, bot], dim=0) / math.sqrt(2)


def random_hadamard_matrix(dim: int, seed: int = 0) -> "torch.Tensor":
    """Block-diagonal Hadamard + 随机符号翻转.

    Args:
        dim: 矩阵维度 (不必是 2 的幂)
        seed: 确定性种子 (部署时只需存 seed，不需存矩阵)

    Returns:
        [dim, dim] 正交矩阵，H @ H^T ≈ I
    """
    import torch

    block_size = _largest_power_of_2_factor(dim)
    n_blocks = dim // block_size

    H_block = _hadamard_base(block_size)
    blocks = [H_block for _ in range(n_blocks)]
    H = torch.block_diag(*blocks)

    gen = torch.Generator()
    gen.manual_seed(seed)
    signs = torch.randint(0, 2, (dim,), generator=gen).float() * 2 - 1
    H = H * signs.unsqueeze(0)

    return H


def hadamard_rotate(W: "torch.Tensor", H: "torch.Tensor") -> "torch.Tensor":
    """W' = W @ H^T — 旋转权重的输入列."""
    return W @ H.t()


def hadamard_unrotate(W: "torch.Tensor", H: "torch.Tensor") -> "torch.Tensor":
    """W_approx = W @ H — Hadamard 反旋转 (H 正交: H^{-1} = H^T, 但因为符号翻转 H ≠ H^T, 所以用 H)."""
    return W @ H
