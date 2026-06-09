"""KernelDescriptor 与 KernelBackendRegistry.

每个 ``KernelDescriptor`` 用纯数据描述一个 W4/W8 weight-only 推理内核
的关键属性 (支持的 bits / group / 批大小甜区 / 融合特性), 不依赖任何
重型运行时, 因此在 Mac / CI 上也能完整加载并做选择决策。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = ["FusionFeatures", "KernelDescriptor", "KernelBackendRegistry"]


@dataclass(frozen=True)
class FusionFeatures:
    """单个内核已经做了哪些算子融合 / 数据搬运优化."""

    # 反量化与 matmul 融合 (避免显式 dequant 中间张量)
    fused_dequant_matmul: bool = False
    # 零点 (zero-point) 预融合 到 scales/bias, 运行时不再读 qzeros
    zero_point_prefused: bool = False
    # 权重布局已离线 repack 成 tensor-core 友好的 tile
    weight_repacked: bool = False
    # 支持 GPTQ desc_act (activation ordering) 列重排
    supports_act_order: bool = False
    # M>1 批量路径会缓存 FP16 反量化权重 (Marlin / OAWQ 思路)
    fp16_weight_cache: bool = False
    # 支持 Ampere 2:4 结构稀疏
    sparse_2_4: bool = False
    # 是否单 kernel 写回 (即融合了 epilogue: bias / residual / act)
    fused_epilogue: bool = False


@dataclass(frozen=True)
class KernelDescriptor:
    """单个推理内核的元信息 — Planner / Selector 用它做决策."""

    name: str
    source_url: str = ""
    # 支持的 weight bits
    weight_bits: tuple[int, ...] = (4,)
    # 支持的 activation bits (16 = FP16, 8 = INT8, 4 = INT4)
    activation_bits: tuple[int, ...] = (16,)
    # 支持的 group size; 0 表示 per-tensor, -1 表示 per-channel
    group_sizes: tuple[int, ...] = (128,)
    # 适配的硬件平台 (与 HardwareConfig.target_platform 对齐)
    platforms: tuple[str, ...] = ("nvidia_cuda",)
    # 最低 compute capability (NVIDIA) — Orin = 8.7, A10/Ampere = 8.0
    min_compute_capability: float = 0.0
    # 批大小甜区 [M_lo, M_hi] (推荐使用区间), 超出时仍可跑但加速比下降
    batch_sweet_spot: tuple[int, int] = (1, 8)
    # 支持的最大批大小; -1 表示无上限
    max_batch: int = -1
    # 是否对称量化 (Marlin 0.1 仅支持对称)
    symmetric_only: bool = False
    # 该内核的融合特性
    features: FusionFeatures = field(default_factory=FusionFeatures)
    # 软依赖 python 包名 (用于运行时探测可用性)
    python_package: Optional[str] = None
    # 短说明
    notes: str = ""

    def supports(
        self,
        *,
        bits: int,
        group_size: int,
        platform: str,
        compute_capability: float = 0.0,
        symmetric: bool = True,
    ) -> bool:
        """硬过滤: 这个内核能否跑给定的 (bits, group, hw)."""
        if bits not in self.weight_bits:
            return False
        if group_size not in self.group_sizes:
            return False
        if platform not in self.platforms:
            return False
        if self.min_compute_capability and compute_capability < self.min_compute_capability:
            return False
        if self.symmetric_only and not symmetric:
            return False
        return True

    def score_for_batch(self, batch: int) -> float:
        """给定批大小, 估算该内核相对其他内核的相对优势分数 (越高越合适).

        简单分段函数: 落在 sweet spot 内 = 1.0; 在外按距离衰减。
        """
        lo, hi = self.batch_sweet_spot
        if batch < lo:
            # 例: GEMV 内核在 batch=1 最佳, batch=4 时分数下降
            return max(0.2, 1.0 - (lo - batch) * 0.1)
        if batch > hi:
            if self.max_batch != -1 and batch > self.max_batch:
                return 0.0
            return max(0.1, 1.0 - (batch - hi) * 0.05)
        return 1.0


class KernelBackendRegistry:
    """已知 weight-only 量化推理内核的中央注册表."""

    _registry: dict[str, KernelDescriptor] = {}

    @classmethod
    def register(cls, desc: KernelDescriptor) -> None:
        if desc.name in cls._registry:
            return
        cls._registry[desc.name] = desc
        logger.debug(f"Registered kernel backend: {desc.name}")

    @classmethod
    def get(cls, name: str) -> KernelDescriptor:
        if name not in cls._registry:
            raise KeyError(
                f"Unknown kernel backend '{name}'. Available: {cls.available()}"
            )
        return cls._registry[name]

    @classmethod
    def all(cls) -> list[KernelDescriptor]:
        cls._ensure_loaded()
        return list(cls._registry.values())

    @classmethod
    def available(cls) -> list[str]:
        cls._ensure_loaded()
        return list(cls._registry.keys())

    @classmethod
    def _ensure_loaded(cls) -> None:
        if cls._registry:
            return
        # 触发默认后端注册 (惰性导入避免循环)
        from . import backends  # noqa: F401
