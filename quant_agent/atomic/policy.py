"""原子策略引擎 — 渐进压缩 + 诊断证据驱动的神经元级策略.

核心理念: top-down 探索
  1. 首次规划: 从 initial_bits 出发, 用敏感度区分层级
  2. 渐进压缩: eval 通过后, 对误差极低的层继续往下压 (halving)
  3. 失败修复: eval 失败后, 对跳变层定向补救 (提 bits / 换方法 / smooth)

不预设最终精度 — 由闭环探索自动发现每层的真实极限。
"""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from ..config.schema import AtomicQuantConfig, HardwareConfig
from ..core.types import (
    AtomicLayerPlan,
    AtomicQuantPlan,
    DiagnosticReport,
    RemediationAction,
    SensitivityProfile,
)
from ..profiler.lifecycle_tracer import LifecycleTrace

logger = logging.getLogger(__name__)


def create_default_atomic_config() -> AtomicQuantConfig:
    """默认策略 — 平衡精度与压缩."""
    return AtomicQuantConfig(
        initial_bits=8, target_bits=4, min_bits=2,
        protect_ratio=0.05, outlier_threshold_sigma=3.0,
        smooth_alpha=0.5, jump_detection_method="iqr",
    )


def create_aggressive_atomic_config() -> AtomicQuantConfig:
    """激进策略 — 更强压缩, 容忍更多误差."""
    return AtomicQuantConfig(
        initial_bits=8, target_bits=3, min_bits=2,
        protect_ratio=0.03, outlier_threshold_sigma=4.0,
        smooth_alpha=0.3, jump_detection_method="3sigma",
    )


def create_conservative_atomic_config() -> AtomicQuantConfig:
    """保守策略 — 保真优先, 更多保护."""
    return AtomicQuantConfig(
        initial_bits=8, target_bits=4, min_bits=4,
        protect_ratio=0.10, outlier_threshold_sigma=2.5,
        smooth_alpha=0.7, jump_detection_method="mad",
    )


class AtomicPolicyEngine:
    """原子策略引擎 — 渐进压缩."""

    def __init__(self, config: AtomicQuantConfig | None = None) -> None:
        self.config = config or create_default_atomic_config()

    def plan(
        self,
        model_path: str,
        sensitivity: list[SensitivityProfile],
        hardware: HardwareConfig,
        diagnostics: Optional[DiagnosticReport] = None,
        tried_fixes: Optional[set[str]] = None,
    ) -> AtomicQuantPlan:
        """生成原子量化方案.

        无诊断: 基于敏感度的首次 top-down 规划
        有诊断: 基于失败证据的定向修复
        """
        if diagnostics is not None:
            return self._plan_with_diagnostics(
                model_path, sensitivity, hardware, diagnostics, tried_fixes,
            )
        return self._plan_initial(model_path, sensitivity, hardware)

    def plan_compress(
        self,
        current_plan: AtomicQuantPlan,
        jump_layers: set[int],
        tried_fixes: Optional[set[str]] = None,
        neuron_jumps_by_layer: Optional[dict[int, list[int]]] = None,
    ) -> AtomicQuantPlan:
        """渐进压缩 — eval 通过后继续降低 bits.

        跳变层也能压: 跳变的是个别神经元, 不是整层。
        - 没跳变的层 → 直接压 (halving)
        - 有跳变神经元的层 → 也压, 但跳变神经元加 protect_mask 用 high_bits 保护
        - 新 high_bits = 当前 base_bits (上一轮精度作为 outlier 补偿)
        - 有 protect_mask 时自动切 outlier_split
        """
        tried = tried_fixes or set()
        neuron_map = neuron_jumps_by_layer or {}

        new_layers = []
        compressed_count = 0

        for layer_plan in current_plan.layers:
            idx = layer_plan.layer_idx
            new_bits = max(layer_plan.base_bits // 2, self.config.target_bits)
            new_bits = max(new_bits, self.config.min_bits)
            compress_key = f"{idx}:compress_to_{new_bits}"

            can_compress = (
                layer_plan.base_bits > self.config.target_bits
                and compress_key not in tried
            )

            if can_compress:
                prev_bits = layer_plan.base_bits
                # 跳变层: 收集跳变神经元作为 protect_mask, 整层照压
                risky_neurons = neuron_map.get(idx)
                protect_mask = (
                    risky_neurons if risky_neurons
                    else layer_plan.protect_mask
                )
                method = layer_plan.method
                if new_bits <= 4 or protect_mask:
                    method = "outlier_split"

                new_layers.append(AtomicLayerPlan(
                    layer_idx=idx,
                    base_bits=new_bits,
                    high_bits=prev_bits,
                    protect_mask=protect_mask,
                    smooth_mask=layer_plan.smooth_mask,
                    method=method,
                    kv_bits=self._compress_kv_bits(layer_plan.kv_bits, idx, jump_layers),
                    kv_granularity=layer_plan.kv_granularity,
                ))
                compressed_count += 1
            else:
                new_layers.append(layer_plan)

        plan = AtomicQuantPlan(
            plan_id=str(uuid.uuid4())[:8],
            model_name=current_plan.model_name,
            layers=sorted(new_layers, key=lambda l: l.layer_idx),
            source="atomic_policy_compress",
        )

        bits_dist = {}
        for l in new_layers:
            bits_dist[l.base_bits] = bits_dist.get(l.base_bits, 0) + 1
        logger.info(
            f"Compress plan {plan.plan_id}: {compressed_count}/{len(new_layers)} layers compressed "
            f"({len(jump_layers)} layers held due to jumps), "
            f"bits distribution={bits_dist}"
        )

        return plan

    def _compress_kv_bits(
        self, current_kv_bits: int, layer_idx: int, jump_layers: set[int],
    ) -> int:
        """KV cache 也渐进压缩 — 没跳变的层才压."""
        if current_kv_bits <= self.config.kv_target_bits:
            return current_kv_bits
        if layer_idx in jump_layers:
            return current_kv_bits
        return max(current_kv_bits // 2, self.config.kv_target_bits)

    # ---- 首次规划 ----

    def _plan_initial(
        self,
        model_path: str,
        sensitivity: list[SensitivityProfile],
        hardware: HardwareConfig,
    ) -> AtomicQuantPlan:
        """首次规划 — 从 initial_bits 出发, 敏感度区分层级.

        top-down: 所有层从 initial_bits 起步, 非常敏感的层从更高 bits 起步。
        渐进压缩循环会逐步把能承受的层压到 target_bits。
        """
        initial = self.config.initial_bits

        if not sensitivity:
            logger.warning("No sensitivity data, all layers at initial_bits.")
            return AtomicQuantPlan(
                plan_id=str(uuid.uuid4())[:8],
                model_name=model_path,
                source="atomic_policy",
            )

        layers = []
        sorted_by_sensitivity = sorted(
            sensitivity, key=lambda s: s.sensitivity_score, reverse=True,
        )
        n = len(sensitivity)
        top_10_cutoff = max(n // 10, 1)
        top_25_cutoff = max(n // 4, 2)

        for s in sensitivity:
            rank = next(
                i for i, ss in enumerate(sorted_by_sensitivity)
                if ss.layer_idx == s.layer_idx
            )

            if rank < top_10_cutoff:
                base_bits = 16
                method = "uniform"
            elif rank < top_25_cutoff:
                base_bits = min(initial * 2, 16)
                method = "uniform"
            else:
                base_bits = initial
                method = "uniform"

            layers.append(AtomicLayerPlan(
                layer_idx=s.layer_idx,
                base_bits=base_bits,
                high_bits=base_bits,
                method=method,
                kv_bits=self.config.kv_initial_bits,
                kv_granularity=self.config.kv_default_granularity,
            ))

        plan = AtomicQuantPlan(
            plan_id=str(uuid.uuid4())[:8],
            model_name=model_path,
            layers=sorted(layers, key=lambda l: l.layer_idx),
            source="atomic_policy",
        )

        bits_dist = {}
        for l in layers:
            bits_dist[l.base_bits] = bits_dist.get(l.base_bits, 0) + 1
        logger.info(
            f"Initial plan {plan.plan_id}: {len(layers)} layers, "
            f"bits distribution={bits_dist}"
        )

        return plan

    # ---- 失败后修复 ----

    def _plan_with_diagnostics(
        self,
        model_path: str,
        sensitivity: list[SensitivityProfile],
        hardware: HardwareConfig,
        diagnostics: DiagnosticReport,
        tried_fixes: Optional[set[str]] = None,
    ) -> AtomicQuantPlan:
        """失败修复 — 对跳变/高误差层定向补救.

        不重新规划整个模型, 而是在上一轮 plan 基础上修补问题层。
        修复方向是 bottom-up (提 bits), 与渐进压缩的 top-down 方向互补。
        """
        tried = tried_fixes or set()

        base_plan = self._plan_initial(model_path, sensitivity, hardware)

        layer_plans = {l.layer_idx: l for l in base_plan.layers}
        diag_by_layer = {d.layer_idx: d for d in diagnostics.layer_diagnostics}

        actions = []

        for layer_idx in diagnostics.jump_layers:
            diag = diag_by_layer.get(layer_idx)
            if diag is None:
                continue
            plan = layer_plans.get(layer_idx)
            if plan is None:
                continue

            action = self._decide_remediation(plan, diag, tried)
            if action.action != "ok":
                actions.append(action)
                self._apply_remediation(plan, action)

        for layer_idx in diagnostics.high_error_layers:
            if layer_idx in diagnostics.jump_layers:
                continue
            diag = diag_by_layer.get(layer_idx)
            if diag is None:
                continue
            plan = layer_plans.get(layer_idx)
            if plan is None:
                continue

            action = self._decide_remediation(plan, diag, tried)
            if action.action != "ok":
                actions.append(action)
                self._apply_remediation(plan, action)

        revised = AtomicQuantPlan(
            plan_id=str(uuid.uuid4())[:8],
            model_name=model_path,
            layers=sorted(layer_plans.values(), key=lambda l: l.layer_idx),
            source="atomic_policy_revised",
        )

        logger.info(
            f"Revised plan {revised.plan_id}: {len(actions)} remediation actions "
            f"({', '.join(a.action for a in actions)})"
        )

        diagnostics.remediation_actions = actions
        return revised

    def _decide_remediation(
        self,
        plan: AtomicLayerPlan,
        diag,
        tried: set[str],
    ) -> RemediationAction:
        """为单层决定补救动作, 避免重复已试过的修复.

        修复升级链 (neuron-level 精准 → layer-level 粗粒度):
        protect_neurons → smooth_neurons → bump_bits → bump_kv → switch_method → add_smooth → skip_layer
        """
        layer_idx = plan.layer_idx
        fix_key = lambda action: f"{layer_idx}:{action}"

        # 优先: neuron-level 精准修复 (不影响整层精度)
        if diag.is_jump and diag.top_error_neurons:
            neuron_indices = [n.neuron_idx for n in diag.top_error_neurons]

            if fix_key("protect_neurons") not in tried:
                return RemediationAction(
                    layer_idx=layer_idx,
                    action="protect_neurons",
                    details={
                        "protect_indices": neuron_indices,
                        "method": "outlier_split",
                    },
                )

            if fix_key("smooth_neurons") not in tried:
                return RemediationAction(
                    layer_idx=layer_idx,
                    action="smooth_neurons",
                    details={"smooth_indices": neuron_indices},
                )

        # 次选: layer-level 粗粒度修复
        if diag.is_jump and diag.activation_mse > 0:
            if fix_key("bump_bits") not in tried:
                return RemediationAction(
                    layer_idx=layer_idx,
                    action="bump_bits",
                    details={"new_base_bits": min(plan.base_bits * 2, 16)},
                )

        if diag.kv_key_mse > 0 or diag.kv_value_mse > 0:
            kv_drift = (diag.kv_key_mse + diag.kv_value_mse) / 2
            if kv_drift > 0.01 and fix_key("bump_kv") not in tried:
                return RemediationAction(
                    layer_idx=layer_idx,
                    action="bump_kv",
                    details={"new_kv_bits": min(plan.kv_bits * 2, 16),
                             "granularity": "per_head"},
                )

        if diag.param_perturbation > 0.1:
            if fix_key("switch_method") not in tried:
                new_method = {
                    "uniform": "outlier_split",
                    "outlier_split": "neuron_mixed",
                    "neuron_mixed": "neuron_mixed",
                }.get(plan.method, "outlier_split")
                return RemediationAction(
                    layer_idx=layer_idx,
                    action="switch_method",
                    details={"new_method": new_method},
                )

        if diag.activation_mse > 0:
            if fix_key("add_smooth") not in tried:
                return RemediationAction(
                    layer_idx=layer_idx,
                    action="add_smooth",
                    details={"alpha": self.config.smooth_alpha},
                )

        if fix_key("skip_layer") not in tried:
            return RemediationAction(
                layer_idx=layer_idx,
                action="skip_layer",
                details={"keep_fp16": True},
            )

        return RemediationAction(layer_idx=layer_idx, action="ok")

    @staticmethod
    def _apply_remediation(
        plan: AtomicLayerPlan,
        action: RemediationAction,
    ) -> None:
        """将补救动作应用到层计划."""
        if action.action == "protect_neurons":
            plan.protect_mask = action.details.get("protect_indices", plan.protect_mask)
            plan.method = action.details.get("method", "outlier_split")

        elif action.action == "smooth_neurons":
            plan.smooth_mask = action.details.get("smooth_indices", plan.smooth_mask)

        elif action.action == "bump_bits":
            plan.base_bits = action.details.get("new_base_bits", plan.base_bits)

        elif action.action == "bump_kv":
            plan.kv_bits = action.details.get("new_kv_bits", plan.kv_bits)
            plan.kv_granularity = action.details.get("granularity", plan.kv_granularity)

        elif action.action == "switch_method":
            plan.method = action.details.get("new_method", plan.method)

        elif action.action == "add_smooth":
            plan.smooth_mask = plan.smooth_mask or []

        elif action.action == "skip_layer":
            plan.base_bits = 16
            plan.high_bits = 16
            plan.method = "uniform"
