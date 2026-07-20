"""跳变检测器 — 基于误差梯度的量化跳变识别.

支持三种阈值方法 (来自 scripts/threshold_analysis.py 的实验验证):
- 3sigma: mean + 3 * std (正态分布适用)
- iqr:    Q3 + 1.5 * IQR (非正态稳健, 默认推荐)
- mad:    median + 3 * MAD * 1.4826 (极端值稳健)

对三个信号独立检测: 激活误差、KV 漂移、参数扰动。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .lifecycle_tracer import LifecycleTrace

logger = logging.getLogger(__name__)


class JumpType(Enum):
    """跳变类型分类."""
    GRADUAL = "gradual"        # 渐进式: 误差逐层缓慢积累
    SUDDEN = "sudden"          # 突变式: 某层误差陡增
    CUMULATIVE = "cumulative"  # 累积式: 多层连续小跳变叠加
    CASCADING = "cascading"    # 级联式: 一层跳变引发后续层放大


@dataclass
class NeuronJump:
    """单个神经元的跳变事件."""

    neuron_idx: int
    error: float = 0.0
    threshold: float = 0.0
    severity: float = 0.0  # error / threshold


@dataclass
class JumpEvent:
    """一次跳变事件."""

    layer_idx: int
    error_gradient: float = 0.0
    threshold: float = 0.0
    severity: float = 0.0     # error_gradient / threshold
    signal_source: str = ""   # activation | kv_cache | parameter
    jump_type: JumpType = JumpType.SUDDEN
    neuron_jumps: list[NeuronJump] = field(default_factory=list)
    per_module_neuron_jumps: dict[str, list[NeuronJump]] = field(default_factory=dict)
    error_amplification: float = 1.0


class JumpDetector:
    """量化跳变检测器."""

    def __init__(self, method: str = "iqr", sigma: float = 3.0) -> None:
        if method not in ("3sigma", "iqr", "mad"):
            raise ValueError(f"Unknown method: {method}. Use '3sigma', 'iqr', or 'mad'.")
        self._method = method
        self._sigma = sigma

    def detect(self, trace: LifecycleTrace) -> list[JumpEvent]:
        """在三个信号中检测跳变, 按 layer_idx 合并去重, 附带 per-neuron 归因."""
        jumps: dict[int, JumpEvent] = {}

        for signal_name, curve in [
            ("activation", trace.error_curve),
            ("kv_cache", trace.kv_drift_curve),
            ("parameter", trace.param_perturb_curve),
        ]:
            signal_jumps = self._detect_in_curve(curve, signal_name)
            for j in signal_jumps:
                if j.layer_idx not in jumps or j.severity > jumps[j.layer_idx].severity:
                    jumps[j.layer_idx] = j

        # per-neuron 归因: 对每个跳变层找出具体跳变神经元
        snap_by_layer = {s.layer_idx: s for s in trace.snapshots}
        for layer_idx, jump in jumps.items():
            snap = snap_by_layer.get(layer_idx)
            if snap is None:
                continue

            neuron_jumps: list[NeuronJump] = []
            per_module_jumps: dict[str, list[NeuronJump]] = {}

            if snap.per_neuron_weight_mse:
                all_errors: list[float] = []
                for module_key, module_errors in snap.per_neuron_weight_mse.items():
                    all_errors.extend(module_errors)
                    module_nj = self.detect_neuron_jumps(module_errors)
                    if module_nj:
                        per_module_jumps[module_key] = module_nj
                if all_errors:
                    neuron_jumps.extend(self.detect_neuron_jumps(all_errors))

            # 来源 2: per-dim 激活误差
            if snap.per_dim_activation_mse:
                act_jumps = self.detect_neuron_jumps(snap.per_dim_activation_mse)
                existing_indices = {nj.neuron_idx for nj in neuron_jumps}
                for nj in act_jumps:
                    if nj.neuron_idx not in existing_indices:
                        neuron_jumps.append(nj)

            jump.neuron_jumps = sorted(
                neuron_jumps, key=lambda nj: nj.severity, reverse=True,
            )
            jump.per_module_neuron_jumps = per_module_jumps
            jump.error_amplification = snap.error_amplification

        # 跳变类型分类
        amp_chains = self.find_amplification_chains(trace.amplification_curve)
        chain_layers = set()
        for start, end in amp_chains:
            for l in range(start, end + 1):
                chain_layers.add(l)

        for layer_idx, jump in jumps.items():
            if jump.error_amplification > 1.5 and layer_idx in chain_layers:
                jump.jump_type = JumpType.CASCADING
            elif jump.severity > 3.0:
                jump.jump_type = JumpType.SUDDEN
            elif layer_idx in chain_layers:
                jump.jump_type = JumpType.CUMULATIVE
            else:
                jump.jump_type = JumpType.GRADUAL

        result = sorted(jumps.values(), key=lambda j: j.severity, reverse=True)

        if result:
            total_neurons = sum(len(j.neuron_jumps) for j in result)
            logger.info(
                f"Jump detection ({self._method}): {len(result)} jumps found "
                f"({total_neurons} neurons). "
                f"Worst: layer {result[0].layer_idx} "
                f"(severity={result[0].severity:.2f}x, source={result[0].signal_source})"
            )
        else:
            logger.info(f"Jump detection ({self._method}): no jumps found")

        return result

    def _detect_in_curve(
        self,
        curve: list[float],
        signal_name: str,
    ) -> list[JumpEvent]:
        """在单个误差曲线中检测跳变."""
        if len(curve) < 3:
            return []

        gradients = [curve[i] - curve[i - 1] for i in range(1, len(curve))]
        positive_grads = [g for g in gradients if g > 0]

        if not positive_grads:
            return []

        threshold = self._compute_threshold(gradients)
        if threshold <= 0:
            return []

        jumps = []
        for i, grad in enumerate(gradients):
            if grad > threshold:
                layer_idx = i + 1
                severity = grad / threshold
                jumps.append(JumpEvent(
                    layer_idx=layer_idx,
                    error_gradient=grad,
                    threshold=threshold,
                    severity=severity,
                    signal_source=signal_name,
                ))

        return jumps

    def _compute_threshold(self, values: list[float]) -> float:
        """根据方法计算跳变阈值."""
        if not values:
            return 0.0

        if self._method == "3sigma":
            return self._threshold_sigma(values)
        elif self._method == "iqr":
            return self._threshold_iqr(values)
        elif self._method == "mad":
            return self._threshold_mad(values)
        return 0.0

    def _threshold_sigma(self, values: list[float]) -> float:
        n = len(values)
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n
        std = math.sqrt(variance) if variance > 0 else 0.0
        return mean + self._sigma * std

    def _threshold_iqr(self, values: list[float]) -> float:
        sorted_v = sorted(values)
        n = len(sorted_v)
        q1_idx = n // 4
        q3_idx = (3 * n) // 4
        q1 = sorted_v[q1_idx]
        q3 = sorted_v[q3_idx]
        iqr = q3 - q1
        return q3 + 1.5 * iqr

    def _threshold_mad(self, values: list[float]) -> float:
        sorted_v = sorted(values)
        median = sorted_v[len(sorted_v) // 2]
        abs_devs = sorted(abs(v - median) for v in values)
        mad = abs_devs[len(abs_devs) // 2]
        return median + self._sigma * mad * 1.4826

    def detect_neuron_jumps(self, errors: list[float]) -> list[NeuronJump]:
        """对 per-neuron 误差向量做统计异常检测, 找出跳变神经元."""
        if len(errors) < 3:
            return []

        threshold = self._compute_threshold(errors)
        if threshold <= 0:
            return []

        jumps = []
        for idx, e in enumerate(errors):
            if e > threshold:
                jumps.append(NeuronJump(
                    neuron_idx=idx,
                    error=e,
                    threshold=threshold,
                    severity=e / threshold,
                ))
        return jumps

    def find_amplification_chains(
        self,
        amplification_curve: list[float],
    ) -> list[tuple[int, int]]:
        """找连续误差放大段 (amplification > 1), 返回 (start, end) 列表.

        放大链的源头层（start）最需要保护 — 它的量化误差会被后续层不断放大。
        """
        chains: list[tuple[int, int]] = []
        if not amplification_curve:
            return chains

        start: Optional[int] = None
        for i, amp in enumerate(amplification_curve):
            if amp > 1.0:
                if start is None:
                    start = i
            else:
                if start is not None:
                    chains.append((start, i - 1))
                    start = None

        if start is not None:
            chains.append((start, len(amplification_curve) - 1))

        return chains

    def predict_jump_risk(
        self,
        sensitivity: list,
    ) -> list[float]:
        """量化前跳变风险预测.

        基于实验观察 (scripts/jump_statistics.py):
        - 深层更容易跳变
        - 高 outlier_ratio 更容易跳变
        - 高 activation_p999 更容易跳变
        - 高 hessian_trace 更容易跳变
        """
        if not sensitivity:
            return []

        n = len(sensitivity)
        risks = []

        for s in sensitivity:
            depth_factor = s.layer_idx / max(n - 1, 1)

            outlier_factor = min(s.outlier_ratio / 0.01, 1.0) if s.outlier_ratio > 0 else 0.0

            act_range = s.activation_p999 - s.activation_min if s.activation_p999 > 0 else 0.0
            max_act_range = max(
                (p.activation_p999 - p.activation_min for p in sensitivity),
                default=1.0,
            )
            act_factor = act_range / max_act_range if max_act_range > 0 else 0.0

            hessian_factor = 0.0
            if s.hessian_trace > 0:
                max_hessian = max((p.hessian_trace for p in sensitivity), default=1.0)
                hessian_factor = s.hessian_trace / max_hessian if max_hessian > 0 else 0.0

            risk = (
                0.2 * depth_factor
                + 0.35 * outlier_factor
                + 0.25 * act_factor
                + 0.2 * hessian_factor
            )
            risks.append(min(risk, 1.0))

        return risks
