"""内核选择器 — 给定 shape / bits / 硬件, 选最合适的 weight-only 推理内核.

主入口 ``select_kernel(...)`` 返回排序后的候选列表 + 推荐项, 供:
- Planner: 把"该层在目标硬件上的最佳后端"作为 plan metadata 写入
- Modifier: 根据后端要求把权重导出成对应布局 (e.g. Marlin packed)
- perf_predict: 用候选后端的 sweet-spot / 融合特性修正延迟估算
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from ...config.schema import HardwareConfig
from .registry import KernelBackendRegistry, KernelDescriptor

logger = logging.getLogger(__name__)

__all__ = ["KernelSelection", "select_kernel"]


@dataclass
class KernelSelection:
    """``select_kernel`` 的返回结构."""

    recommended: Optional[KernelDescriptor]
    candidates: list[KernelDescriptor]
    reason: str = ""


@lru_cache(maxsize=64)
def _is_package_installed(pkg: Optional[str]) -> bool:
    """空字符串 / None 视为"无依赖", 默认可用."""
    if not pkg:
        return True
    return importlib.util.find_spec(pkg) is not None


def _parse_compute_capability(cc: Optional[str | float]) -> float:
    if cc is None:
        return 0.0
    if isinstance(cc, (int, float)):
        return float(cc)
    try:
        return float(cc)
    except ValueError:
        return 0.0


def select_kernel(
    *,
    bits: int,
    group_size: int,
    hardware: HardwareConfig,
    batch: int = 1,
    symmetric: bool = True,
    activation_bits: int = 16,
    preference: Optional[list[str]] = None,
) -> KernelSelection:
    """硬件感知的内核选择.

    选择策略:
    1. 硬过滤: 平台 / bits / group / compute capability / 对称性 / 已安装 python 包
    2. 偏好直通: 若 ``preference`` (或 ``hardware.kernel_backend_preference``)
       第一个出现在候选里的名字, 直接推荐
    3. 自动排序: 偏好顺序 > 批大小甜区匹配分数 > 融合特性数量

    参数:
        bits:             权重位宽 (4 / 8)
        group_size:       量化分组大小 (-1 = per-channel)
        hardware:         目标硬件配置
        batch:            目标批大小 (用来匹配 GEMV vs GEMM)
        symmetric:        是否对称量化 (Marlin 0.1 仅支持对称)
        activation_bits:  16 = W4A16, 8 = W4A8
        preference:       可选 override; None 时自动读 ``hardware.kernel_backend_preference``
    """
    registry_all = KernelBackendRegistry.all()
    cc = _parse_compute_capability(getattr(hardware, "compute_capability", None))

    # 自动从 HardwareConfig 拾取偏好 (调用方可显式覆盖)
    if preference is None:
        preference = getattr(hardware, "kernel_backend_preference", None)

    # --- 硬过滤: 平台 / bits / group / cc / 对称性 / activation / 已安装 ---
    candidates = [
        d for d in registry_all
        if d.supports(
            bits=bits,
            group_size=group_size,
            platform=hardware.target_platform,
            compute_capability=cc,
            symmetric=symmetric,
        )
        and activation_bits in d.activation_bits
        and _is_package_installed(d.python_package)
    ]

    if not candidates:
        logger.warning(
            f"No kernel backend supports bits={bits} group={group_size} "
            f"platform={hardware.target_platform} cc={cc} sym={symmetric}. "
            f"Falling back to torch_triton."
        )
        try:
            fallback = KernelBackendRegistry.get("torch_triton")
            return KernelSelection(
                recommended=fallback,
                candidates=[fallback],
                reason="no-match-fallback",
            )
        except KeyError:
            return KernelSelection(recommended=None, candidates=[], reason="no-match")

    # --- 偏好直通 ---
    if preference:
        pref_to_desc = {d.name: d for d in candidates}
        for name in preference:
            if name in pref_to_desc:
                return KernelSelection(
                    recommended=pref_to_desc[name],
                    candidates=_sort_candidates(candidates, batch, preference),
                    reason=f"user-preference:{name}",
                )

    # --- 排序: 批大小分数 + 融合特性数量 ---
    sorted_cands = _sort_candidates(candidates, batch, preference)
    return KernelSelection(
        recommended=sorted_cands[0],
        candidates=sorted_cands,
        reason=f"auto-best-for-batch-{batch}",
    )


def _feature_count(d: KernelDescriptor) -> int:
    """已实现的融合特性数 (越多越倾向选择)."""
    f = d.features
    return sum([
        f.fused_dequant_matmul,
        f.zero_point_prefused,
        f.weight_repacked,
        f.supports_act_order,
        f.fp16_weight_cache,
        f.sparse_2_4,
        f.fused_epilogue,
    ])


def _sort_candidates(
    candidates: list[KernelDescriptor],
    batch: int,
    preference: Optional[list[str]],
) -> list[KernelDescriptor]:
    pref_index = {name: i for i, name in enumerate(preference or [])}

    def key(d: KernelDescriptor):
        # 偏好列表中越靠前越优先 (负号取反), 未列出的视为最大
        pref_rank = pref_index.get(d.name, len(pref_index) + 100)
        return (
            pref_rank,
            -d.score_for_batch(batch),
            -_feature_count(d),
            d.name,
        )

    return sorted(candidates, key=key)
