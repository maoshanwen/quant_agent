"""确定性 Planner — 基于敏感度 + 内存预算生成 QuantPlan.

核心策略 (M1):
1. 按 sensitivity_score 排序所有层
2. 敏感层分配高精度 (8/16 bit)
3. 不敏感层分配低精度 (4 bit)
4. 受 peak_memory_gb 约束，贪心分配

LUT-aware 增强 (M1.5):
5. 若 ``hardware.kernel_lut_path`` 存在 LUT, 在贪心结束后做一次
   "speed trim" — 对低敏感度的层尝试降一档 bits, 如果 LUT-aware
   预测 tpot 改善超过 ``_TPOT_TRIM_GAIN_PCT``, 接受降档。
6. 最终把 ``predicted_tpot_ms`` / ``predicted_decode_tps`` 写回
   ``QuantPlan``, 供 metrics + 下一轮使用。
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Optional

from ..config.schema import AgentConfig, HardwareConfig, QuantSearchSpace
from ..core.types import QuantPlan, LayerQuantSpec, SensitivityProfile
from ..profiler.memory_calc import compute_total_memory
from ..profiler.kernel_bench import KernelBenchLUT
from ..profiler.perf_predict import predict_decode_with_kernel_lut

logger = logging.getLogger(__name__)

# trim 一档 bits 至少要把 tpot 改善 3% 才接受 (避免噪声触发降档)
_TPOT_TRIM_GAIN_PCT = 3.0


class DeterministicPlanner:
    """确定性规则 Planner."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    def plan(
        self,
        sensitivity: list[SensitivityProfile],
        hardware: HardwareConfig,
        search_space: QuantSearchSpace,
        llm_hints: Optional[list[QuantPlan]] = None,
    ) -> Optional[QuantPlan]:
        """生成量化方案.

        策略: 先全部设为最低精度，然后按敏感度从高到低提升精度，
        直到内存预算用完。
        """
        if not sensitivity:
            logger.warning("No sensitivity data, cannot plan.")
            return None

        num_layers = len(sensitivity)
        available_bits = sorted(search_space.weight_bits)
        min_bits = available_bits[0]
        max_bits = available_bits[-1]
        sensitive_min = search_space.sensitive_layer_min_bits

        sorted_layers = sorted(
            sensitivity, key=lambda s: s.sensitivity_score, reverse=True
        )

        layer_specs: dict[int, LayerQuantSpec] = {}
        for s in sensitivity:
            layer_specs[s.layer_idx] = LayerQuantSpec(
                layer_idx=s.layer_idx,
                weight_bits=min_bits,
                kv_bits=min_bits,
                method=search_space.methods[0] if search_space.methods else "rtn",
            )

        # 贪心提升: 按敏感度从高到低，尝试提升到更高精度
        for s in sorted_layers:
            spec = layer_specs[s.layer_idx]
            for bits in sorted(available_bits, reverse=True):
                if bits <= spec.weight_bits:
                    continue
                spec.weight_bits = bits
                spec.kv_bits = min(bits, max(available_bits))

                trial_plan = QuantPlan(
                    plan_id=str(uuid.uuid4())[:8],
                    model_name=self.config.model.model_name_or_path,
                    layers=list(layer_specs.values()),
                )
                mem = compute_total_memory(
                    self.config.model, trial_plan, hardware
                )
                if mem.within_budget:
                    break
                # 超预算，回退
                spec.weight_bits = min_bits
                spec.kv_bits = min_bits

        # 确保敏感层不低于 sensitive_min_bits
        for s in sorted_layers[:num_layers // 4]:
            spec = layer_specs[s.layer_idx]
            if spec.weight_bits < sensitive_min:
                spec.weight_bits = sensitive_min

        final_plan = QuantPlan(
            plan_id=str(uuid.uuid4())[:8],
            cluster_id="default",
            model_name=self.config.model.model_name_or_path,
            layers=sorted(layer_specs.values(), key=lambda s: s.layer_idx),
            source="deterministic",
        )

        mem = compute_total_memory(self.config.model, final_plan, hardware)
        if not mem.within_budget:
            logger.warning(
                f"Plan exceeds budget: {mem.total_gb:.2f} > {mem.budget_gb:.2f} GB. "
                "Falling back to all-min-bits."
            )
            for spec in final_plan.layers:
                spec.weight_bits = min_bits
                spec.kv_bits = min_bits

        # LUT-aware 二次优化: 对低敏感度层尝试降一档 bits, 看 tpot 是否改善
        lut = self._load_lut(hardware)
        if lut is not None and lut.entries:
            self._speed_trim(
                final_plan, sorted_layers, available_bits,
                sensitive_min, hardware, lut,
            )
            tpot = self._predict_tpot(final_plan, hardware, lut)
            if tpot is not None:
                final_plan.predicted_tpot_ms = tpot
                final_plan.predicted_decode_tps = (
                    1000.0 / tpot if tpot > 0 else 0.0
                )

        logger.info(
            f"Plan {final_plan.plan_id}: "
            f"{sum(1 for s in final_plan.layers if s.weight_bits > min_bits)} layers "
            f"at higher precision"
            + (
                f", tpot={final_plan.predicted_tpot_ms:.2f}ms"
                if final_plan.predicted_tpot_ms > 0 else ""
            )
        )
        return final_plan

    # ------------------------------------------------------------
    # LUT-aware 辅助
    # ------------------------------------------------------------

    def _load_lut(self, hardware: HardwareConfig) -> Optional[KernelBenchLUT]:
        path = hardware.kernel_lut_path
        if not path or not Path(path).exists():
            return None
        try:
            return KernelBenchLUT.load(path)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"Failed to load LUT {path}: {e}")
            return None

    def _predict_tpot(
        self, plan: QuantPlan, hardware: HardwareConfig, lut: KernelBenchLUT,
    ) -> Optional[float]:
        try:
            est = predict_decode_with_kernel_lut(
                self.config.model, hardware, plan, lut,
            )
            return est.decode_tpot_ms if est.decode_tpot_ms > 0 else None
        except Exception as e:  # pragma: no cover
            logger.debug(f"LUT-aware tpot prediction failed: {e}")
            return None

    def _speed_trim(
        self,
        plan: QuantPlan,
        sorted_layers: list[SensitivityProfile],
        available_bits: list[int],
        sensitive_min: int,
        hardware: HardwareConfig,
        lut: KernelBenchLUT,
    ) -> None:
        """对低敏感度的层尝试降一档 bits, 若 tpot 改善 >= 3% 则接受.

        低敏感 = 排序后排在后 50% 的层 (top 50% 不动, 保证质量底线)。
        """
        baseline = self._predict_tpot(plan, hardware, lut)
        if baseline is None:
            return

        spec_by_idx = {s.layer_idx: s for s in plan.layers}
        # 取低敏感度后半段, 从最不敏感开始尝试降档
        low_sensitivity = list(reversed(sorted_layers[len(sorted_layers) // 2:]))

        trimmed = 0
        for s in low_sensitivity:
            spec = spec_by_idx.get(s.layer_idx)
            if spec is None:
                continue
            # 找下一档更低的 bits
            lower = [b for b in available_bits if b < spec.weight_bits]
            if not lower:
                continue
            new_bits = max(lower)
            if new_bits < sensitive_min and s.sensitivity_score > 0.5:
                continue  # 该层虽在后 50% 但仍中度敏感, 不破底线

            old_bits = spec.weight_bits
            spec.weight_bits = new_bits
            candidate = self._predict_tpot(plan, hardware, lut)
            if candidate is None:
                spec.weight_bits = old_bits
                continue
            gain_pct = (baseline - candidate) / baseline * 100
            if gain_pct >= _TPOT_TRIM_GAIN_PCT:
                logger.info(
                    f"speed_trim: layer {s.layer_idx} {old_bits}->{new_bits} "
                    f"bits, tpot {baseline:.2f}->{candidate:.2f}ms (+{gain_pct:.1f}%)"
                )
                baseline = candidate
                trimmed += 1
            else:
                spec.weight_bits = old_bits  # 回退

        if trimmed:
            logger.info(f"speed_trim: downgraded {trimmed} low-sensitivity layers")
