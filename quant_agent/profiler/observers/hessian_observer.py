"""Hessian Observer — 通过 Hessian 累积提取 per-layer 敏感度.

使用 profiler/hessian.py 的数学核心, 在 forward hook 中增量累积
H += sqrt(2) * x @ x^T, 最终提取 trace 作为敏感度信号。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..observer_base import Observer

if TYPE_CHECKING:
    import torch


@Observer.register("hessian")
class HessianObserver(Observer):
    requires_calibration = True

    def __init__(self, offload_to_cpu: bool = True) -> None:
        self._offload = offload_to_cpu
        self._hessians: dict[str, torch.Tensor] = {}
        self._counts: dict[str, torch.Tensor] = {}

    def update(self, observed: torch.Tensor, module_name: str = "") -> None:
        from ..hessian import make_empty_hessian, accumulate_hessian

        inp = observed.detach()
        if inp.dim() == 3:
            inp = inp.reshape(-1, inp.shape[-1])

        num_cols = inp.shape[-1]

        if module_name not in self._hessians:
            device = "cpu" if self._offload else inp.device
            self._hessians[module_name] = make_empty_hessian(num_cols, device)
            import torch
            self._counts[module_name] = torch.tensor(0, dtype=torch.int64, device=device)

        H = self._hessians[module_name]
        n = self._counts[module_name]

        if self._offload:
            inp = inp.cpu()

        H, n = accumulate_hessian(inp.float(), H, n)
        self._hessians[module_name] = H
        self._counts[module_name] = n

    def get_statistics(self) -> dict[str, dict[str, float]]:
        from ..hessian import extract_hessian_trace, extract_hessian_diag_variance

        results = {}
        for name in self._hessians:
            H = self._hessians[name]
            n = self._counts[name]
            results[name] = {
                "trace": extract_hessian_trace(H, n),
                "diag_variance": extract_hessian_diag_variance(H),
            }
        return results

    def reset(self) -> None:
        self._hessians.clear()
        self._counts.clear()
