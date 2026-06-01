"""确定性 Planner — 基于敏感度 + 内存预算生成 QuantPlan.

核心策略 (M1):
1. 按 sensitivity_score 排序所有层
2. 敏感层分配高精度 (8/16 bit)
3. 不敏感层分配低精度 (4 bit)
4. 受 peak_memory_gb 约束，贪心分配
"""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from ..config.schema import AgentConfig, HardwareConfig, QuantSearchSpace
from ..core.types import QuantPlan, LayerQuantSpec, SensitivityProfile
from ..profiler.memory_calc import compute_total_memory

logger = logging.getLogger(__name__)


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

        logger.info(
            f"Plan {final_plan.plan_id}: "
            f"{sum(1 for s in final_plan.layers if s.weight_bits > min_bits)} layers "
            f"at higher precision"
        )
        return final_plan
