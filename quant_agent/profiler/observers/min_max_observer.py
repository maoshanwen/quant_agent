"""MinMax Observer — 激活值的 min / max / 99.9 percentile.

替代 sensitivity.py 中的 analyze_activation_range。
高动态范围 → 可能需要 SmoothQuant 或 per-channel scale。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..observer_base import Observer

if TYPE_CHECKING:
    import torch


@Observer.register("min_max")
class MinMaxObserver(Observer):
    requires_calibration = True

    def __init__(self) -> None:
        self._stats: dict[str, dict[str, float]] = {}

    def update(self, observed: torch.Tensor, module_name: str = "") -> None:
        import torch as _torch

        flat = observed.detach().float().flatten()
        cur_min = flat.min().item()
        cur_max = flat.max().item()
        cur_p999 = _torch.quantile(flat, 0.999).item()

        if module_name in self._stats:
            s = self._stats[module_name]
            s["min"] = min(s["min"], cur_min)
            s["max"] = max(s["max"], cur_max)
            s["p999"] = max(s["p999"], cur_p999)
        else:
            self._stats[module_name] = {"min": cur_min, "max": cur_max, "p999": cur_p999}

    def get_statistics(self) -> dict[str, dict[str, float]]:
        return dict(self._stats)

    def reset(self) -> None:
        self._stats.clear()
