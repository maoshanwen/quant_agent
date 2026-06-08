"""Outlier Observer — 超过 ±Nσ 的权重参数比例.

替代 sensitivity.py 中的 analyze_outlier_ratio。
高 outlier_ratio → 量化困难, 需要更高精度或 clipping。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..observer_base import Observer

if TYPE_CHECKING:
    import torch


@Observer.register("outlier")
class OutlierObserver(Observer):
    requires_calibration = False

    def __init__(self, threshold_sigma: float = 3.0) -> None:
        self._threshold = threshold_sigma
        self._stats: dict[str, float] = {}

    def update(self, observed: torch.Tensor, module_name: str = "") -> None:
        w = observed.detach().float()
        mean = w.mean()
        std = w.std()
        if std > 0:
            ratio = ((w - mean).abs() > self._threshold * std).float().mean().item()
        else:
            ratio = 0.0
        self._stats[module_name] = ratio

    def get_statistics(self) -> dict[str, float]:
        return dict(self._stats)

    def reset(self) -> None:
        self._stats.clear()
