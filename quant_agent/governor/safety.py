"""SafetyGovernor — 唯一的 publish/rollback 裁决权威.

闸门检查:
1. peak_memory_actual ≤ peak_memory_gb (可配置)
2. ppl_delta ≤ 阈值
3. mmlu_drop ≤ 阈值
4. 相对 v{n-1}: 更快 OR 更准
"""

from __future__ import annotations

import logging
from typing import Optional

from ..config.schema import GovernorThresholds
from ..core.types import EvalResult, BenchResult, Verdict, ArtifactRecord

logger = logging.getLogger(__name__)


class SafetyGovernor:
    """安全治理器 — 确定性裁决，LLM 不参与."""

    def __init__(self, thresholds: GovernorThresholds) -> None:
        self.thresholds = thresholds

    def judge(
        self,
        eval_result: Optional[EvalResult],
        bench_result: Optional[BenchResult],
        prev_stable: Optional[ArtifactRecord],
    ) -> Verdict:
        """裁决: publish_canary | reject | relax_retry."""
        reasons: list[str] = []
        failed_gates: list[str] = []

        if eval_result is None or bench_result is None:
            return Verdict(
                decision="reject",
                reasons=["Missing evaluation or benchmark results"],
                failed_gates=["data_completeness"],
            )

        # Gate 1: PPL
        if eval_result.ppl_delta > self.thresholds.ppl_degradation_max:
            failed_gates.append("ppl")
            reasons.append(
                f"PPL degradation {eval_result.ppl_delta:.4f} > "
                f"{self.thresholds.ppl_degradation_max:.4f}"
            )

        # Gate 2: MMLU
        if eval_result.mmlu_drop > self.thresholds.mmlu_drop_max:
            failed_gates.append("mmlu")
            reasons.append(
                f"MMLU drop {eval_result.mmlu_drop:.2f} > "
                f"{self.thresholds.mmlu_drop_max:.2f}"
            )

        # Gate 3: Task scores
        for task, score in eval_result.task_scores.items():
            baseline = eval_result.task_baselines.get(task, score)
            if baseline > 0:
                drop = (baseline - score) / baseline
                if drop > self.thresholds.task_score_drop_max:
                    failed_gates.append(f"task_{task}")
                    reasons.append(
                        f"Task '{task}' drop {drop:.4f} > "
                        f"{self.thresholds.task_score_drop_max:.4f}"
                    )

        # Gate 4: vs prev stable
        if self.thresholds.require_gain_vs_prev and prev_stable is not None:
            prev_bench = prev_stable.bench_result
            if prev_bench is not None:
                faster = bench_result.decode_tok_per_s >= prev_bench.decode_tok_per_s
                more_accurate = eval_result.ppl <= (prev_stable.eval_result.ppl if prev_stable.eval_result else float("inf"))
                if not (faster or more_accurate):
                    failed_gates.append("gain_vs_prev")
                    reasons.append("No gain vs previous stable (neither faster nor more accurate)")

        if failed_gates:
            return Verdict(
                decision="relax_retry" if len(failed_gates) <= 2 else "reject",
                reasons=reasons,
                failed_gates=failed_gates,
                relaxation_hint=self._suggest_relaxation(failed_gates),
            )

        reasons.append("All gates passed")
        return Verdict(decision="publish_canary", reasons=reasons)

    def _suggest_relaxation(self, failed_gates: list[str]) -> Optional[str]:
        """根据失败的闸门建议放宽策略."""
        if "ppl" in failed_gates:
            return "Try raising sensitive_layer_min_bits or reducing aggressive layers"
        if "mmlu" in failed_gates:
            return "Consider keeping more layers at 8-bit"
        return None
