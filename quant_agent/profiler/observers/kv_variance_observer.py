"""KV Variance Observer — KV cache 各 head 的离散度.

替代 sensitivity.py 中的 analyze_kv_head_variance。
高离散度 → per-head 量化优于 per-tensor。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..observer_base import Observer

if TYPE_CHECKING:
    import torch


@Observer.register("kv_variance")
class KVVarianceObserver(Observer):
    requires_calibration = True

    def __init__(self, num_kv_heads: int = 8, head_dim: int = 128) -> None:
        self._num_kv_heads = num_kv_heads
        self._head_dim = head_dim
        self._buffers: dict[str, list] = {}

    def update(self, observed: torch.Tensor, module_name: str = "") -> None:
        self._buffers.setdefault(module_name, []).append(observed.detach().cpu())

    def get_statistics(self) -> dict[str, float]:
        import torch as _torch

        results = {}
        for name, tensors in self._buffers.items():
            all_out = _torch.cat(tensors, dim=0)
            try:
                reshaped = all_out.view(-1, self._num_kv_heads, self._head_dim)
                per_head_var = reshaped.var(dim=0).mean(dim=-1)
                cv = (per_head_var.std() / (per_head_var.mean() + 1e-8)).item()
            except RuntimeError:
                cv = 0.0
            results[name] = cv
        return results

    def reset(self) -> None:
        self._buffers.clear()
