"""Magnitude Observer — 权重的 L2 / Linf 范数.

替代 sensitivity.py 中的 analyze_weight_magnitude。
不需要 calibration 数据, 直接分析权重。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..observer_base import Observer

if TYPE_CHECKING:
    import torch


@Observer.register("magnitude")
class MagnitudeObserver(Observer):
    requires_calibration = False

    def __init__(self) -> None:
        self._stats: dict[str, dict[str, float]] = {}

    def update(self, observed: torch.Tensor, module_name: str = "") -> None:
        import torch as _torch

        w = observed.detach().float()
        self._stats[module_name] = {
            "l2": _torch.norm(w).item(),
            "linf": _torch.max(_torch.abs(w)).item(),
        }

    def get_statistics(self) -> dict[str, dict[str, float]]:
        return dict(self._stats)

    def reset(self) -> None:
        self._stats.clear()
