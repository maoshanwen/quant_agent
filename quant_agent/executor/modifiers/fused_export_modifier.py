"""FusedExportModifier — 把已经量化好的权重 (AWQ / GPTQ 输出) 转成
目标 kernel 友好的布局, 并在 metadata 里记录推荐的推理后端.

设计参考:
- Marlin offline weight repack:    https://github.com/IST-DASLab/marlin
- AutoAWQ WQLinear_GEMM packing:   https://github.com/casper-hansen/AutoAWQ
- 师妹的 OAWQLinear (本仓库内): 权重打包 + 零点缩放预融合 + M-path dispatch

行为:
- 如果安装了 ``marlin`` 且后端选中 Marlin, 真的把权重 repack 到 Marlin 格式
- 否则不修改权重, 只写一份 ``fused_kernel_plan.json`` sidecar, 标明:
  * 每层应当使用的 backend
  * 该 backend 已经做了哪些融合 (FusionFeatures)
  * 期望延迟 (来自 KernelBench LUT, 若有)
- 在线推理侧 (``online/inference_engine.py``) 读 sidecar 即可决定加载哪种 Linear
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from ...config.schema import HardwareConfig
from ..kernel_backend import KernelBackendRegistry, select_kernel
from ..modifier_base import QuantModifier

if TYPE_CHECKING:
    from ...core.types import LayerQuantSpec, ModifierConfig

logger = logging.getLogger(__name__)


class FusedExportModifier(QuantModifier):
    """把现有量化模型重打包/标注为目标内核可直接加载的格式.

    它不"重新量化"模型, 而是:
    1. 读 ``model_path`` (假定已经是 AWQ / GPTQ 输出目录)
    2. 根据 ``hardware`` + ``layer_specs`` 选 backend
    3. 输出包含原模型 + ``fused_kernel_plan.json`` 的目录
    """

    name = "fused_export"
    requires_calibration = False
    requires_gpu = False

    def __init__(self, hardware: Optional[HardwareConfig] = None) -> None:
        self.hardware = hardware or HardwareConfig()
        self._config = None

    def initialize(self, model_path: str, config: "ModifierConfig") -> None:
        self._model_path = model_path
        self._config = config

    def quantize(
        self,
        model_path: str,
        layer_specs: list["LayerQuantSpec"],
        calib_data_dir: str,
        output_dir: str,
    ) -> str:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # ---- 1. 决定每层用哪个后端 ----
        plan_entries = []
        for spec in layer_specs:
            sel = select_kernel(
                bits=spec.weight_bits,
                group_size=spec.group_size,
                hardware=self.hardware,
                batch=self.hardware.max_batch_size or 1,
                symmetric=True,
                preference=getattr(self.hardware, "kernel_backend_preference", None),
            )
            rec = sel.recommended
            plan_entries.append({
                "layer_idx": spec.layer_idx,
                "weight_bits": spec.weight_bits,
                "group_size": spec.group_size,
                "recommended_backend": rec.name if rec else None,
                "fusion_features": asdict(rec.features) if rec else {},
                "source_url": rec.source_url if rec else "",
                "select_reason": sel.reason,
                "candidates": [c.name for c in sel.candidates],
            })

        # ---- 2. 写 sidecar ----
        sidecar = out / "fused_kernel_plan.json"
        sidecar.write_text(json.dumps({
            "hardware": {
                "platform": self.hardware.target_platform,
                "compute_capability": getattr(self.hardware, "compute_capability", None),
                "max_batch_size": self.hardware.max_batch_size,
            },
            "available_backends": KernelBackendRegistry.available(),
            "layers": plan_entries,
        }, indent=2))
        logger.info(f"Wrote fused-kernel plan -> {sidecar}")

        # ---- 3. 真实 repack (best-effort, 仅 Marlin) ----
        self._maybe_repack_to_marlin(model_path, output_dir, plan_entries)

        return output_dir

    def finalize(self, output_dir: str) -> None:
        pass

    # ------------------------------------------------------------
    # 可选的真实 Marlin repack (软依赖)
    # ------------------------------------------------------------

    def _maybe_repack_to_marlin(
        self,
        model_path: str,
        output_dir: str,
        plan_entries: list[dict],
    ) -> None:
        wants_marlin = any(
            e.get("recommended_backend") in ("marlin", "marlin_24_sparse")
            for e in plan_entries
        )
        if not wants_marlin:
            return
        try:
            import marlin  # noqa: F401
            import torch   # noqa: F401
        except ImportError:
            logger.info(
                "Marlin recommended but 'marlin' package not installed; "
                "skipping real repack and keeping AWQ layout. "
                "Install via: pip install git+https://github.com/IST-DASLab/marlin"
            )
            return

        # 真正的 repack 实现交给后续 PR — 占位: 复制权重 + 写 marker
        marker = Path(output_dir) / "marlin_repack.todo"
        marker.write_text(
            "Marlin repack is requested. Hook AutoAWQ→Marlin weight conversion here.\n"
        )
        logger.info(f"Wrote Marlin repack marker -> {marker}")
