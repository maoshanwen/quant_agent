"""Agent 主循环 — FSM 驱动的自主运行引擎.

核心流程:
  Trigger → 收集数据 → 微调(学习) → 规划量化 → 执行量化 → 评估 → 实测 → 发布

"越用越好用"的关键在 Finetuning 阶段:
  积累的任务数据 → QLoRA 微调 → 模型在任务上变强 → 再量化这个更强的模型
  每轮迭代: 模型既学到新知识(微调), 又保持小体积(量化)
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from ..config.schema import AgentConfig
from .fsm import FSM, State
from .types import QuantPlan, ArtifactRecord
from ..world import WorldModel, IterationTrigger, TaskRouter
from ..profiler.sensitivity import SensitivityAnalyzer
from ..profiler.memory_calc import compute_total_memory
from ..profiler.hardware_metrics import MetricsReporter
from ..profiler.kernel_bench import KernelBench, KernelBenchLUT
from ..planner.deterministic import DeterministicPlanner
from ..planner.llm_advisor import LLMAdvisor
from ..executor import QuantEngine, CalibCurator, Trainer
from ..evaluator import EvalRunner, HardwareBench
from ..governor import SafetyGovernor, ArtifactRegistry

logger = logging.getLogger(__name__)


class AgentLoop:
    """FSM 驱动的 Agent 主循环."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.fsm = FSM()

        self.world_model = WorldModel()
        # Seed the default task cluster so standalone runs can start immediately.
        self.world_model.get_or_create_cluster("default")
        self.trigger = IterationTrigger(config.trigger)
        self.router = TaskRouter()
        self.sensitivity_analyzer = SensitivityAnalyzer()
        self.planner = DeterministicPlanner(config)
        self.llm_advisor = LLMAdvisor(config) if config.llm_enabled else None
        self.quant_engine = QuantEngine()
        self.calib_curator = CalibCurator(config)
        self.trainer = Trainer(config.training)
        self.eval_runner = EvalRunner(config.eval)
        self.bench = HardwareBench(config.hardware)
        self.governor = SafetyGovernor(config.governor)
        self.registry = ArtifactRegistry(config.registry_dir)
        self.metrics = MetricsReporter(config.hardware)
        self.kernel_bench = KernelBench(config.hardware)

        self._current_cluster: str = "default"
        self._current_plan: Optional[QuantPlan] = None
        self._current_artifact: Optional[ArtifactRecord] = None
        self._finetuned_model_path: Optional[str] = None
        self._current_arch = config.model  # ModelArchConfig used for metrics

        # 启动时打印硬件规格 + 自动选的 kernel
        self.metrics.report_boot()

    def run(self, max_iterations: int = 0) -> None:
        logger.info(f"Agent started. State: {self.fsm.state.value}")
        iteration = 0

        while True:
            if max_iterations > 0 and iteration >= max_iterations:
                logger.info(f"Reached max iterations ({max_iterations}), stopping.")
                break

            state = self.fsm.state
            handler = getattr(self, f"_handle_{state.value}", None)
            if handler is None:
                logger.error(f"No handler for state: {state.value}")
                break

            event = handler()
            if event is None:
                time.sleep(1)
                continue

            self.fsm.transition(event)
            if state in (State.STABLE, State.ROLLING_BACK):
                iteration += 1

    # ---- 状态处理器 ----

    def _handle_idle(self) -> Optional[str]:
        cluster_id = self.trigger.check(self.world_model)
        if cluster_id is not None:
            self._current_cluster = cluster_id
            logger.info(f"Trigger fired for cluster: {cluster_id}")
            return "trigger"
        time.sleep(self.config.trigger.periodic_interval_hours * 0.01)
        return None

    def _handle_collecting(self) -> Optional[str]:
        calib_data = self.calib_curator.prepare(self._current_cluster)
        if calib_data is not None:
            logger.info("Calibration data ready.")
            return "calib_ready"
        return None

    def _handle_finetuning(self) -> Optional[str]:
        """微调阶段 — "越用越好用"的核心.

        检查是否有足够的任务数据:
        - 有: QLoRA 微调 → 模型在任务上变强 → 用微调后的模型做后续量化
        - 没有: 跳过微调, 用原始模型量化 (第一轮通常走这条路)
        """
        if not self.config.training.enabled:
            logger.info("Training disabled, skipping finetuning.")
            self._finetuned_model_path = None
            return "skip_finetune"

        if self.config.training.data_source == "quant_task":
            train_data_dir = self.config.training.quant_task_data_path
        else:
            train_data_dir = self.config.calib_data_dir

        if not self.trainer.has_enough_data(train_data_dir):
            logger.info(
                f"Not enough training data (need {self.config.training.min_samples_to_train}), "
                "skipping finetuning."
            )
            self._finetuned_model_path = None
            return "skip_finetune"

        output_dir = f"{self.config.log_dir}/finetune_{self._current_cluster}_v{self.registry.next_version(self._current_cluster)}"

        # 断点续跑: 已有同版本微调产物则直接复用, 避免重复微调
        if self.config.training.reuse_finetuned:
            existing = self._find_existing_finetuned(output_dir)
            if existing:
                self._finetuned_model_path = existing
                logger.info(f"Reusing existing finetuned model → {existing}")
                return "finetune_done"

        self._finetuned_model_path = self.trainer.train(
            base_model_path=self.config.model.model_name_or_path,
            train_data_path=train_data_dir,
            output_dir=output_dir,
        )
        logger.info(f"Finetuning done → {self._finetuned_model_path}")
        return "finetune_done"

    @staticmethod
    def _find_existing_finetuned(output_dir: str) -> Optional[str]:
        """查找已存在的微调产物 (merged 优先), 用于断点续跑."""
        from pathlib import Path

        for candidate in (Path(output_dir) / "merged", Path(output_dir)):
            if (candidate / "config.json").exists():
                return str(candidate)
        return None

    def _handle_planning(self) -> Optional[str]:
        # 用微调后的模型做敏感度分析 (如果有)
        model_for_analysis = self.config.model
        if self._finetuned_model_path:
            from ..profiler.model_arch import parse_hf_config
            parsed = parse_hf_config(self._finetuned_model_path)
            if parsed:
                model_for_analysis = parsed

        sensitivity = self.sensitivity_analyzer.analyze(
            model_for_analysis, self._current_cluster
        )
        llm_hints = None
        if self.llm_advisor:
            llm_hints = self.llm_advisor.generate_candidates(
                sensitivity, self.config
            )

        self._current_plan = self.planner.plan(
            sensitivity=sensitivity,
            hardware=self.config.hardware,
            search_space=self.config.search_space,
            llm_hints=llm_hints,
        )
        if self._current_plan is not None:
            mem = compute_total_memory(
                self.config.model, self._current_plan, self.config.hardware
            )
            self._current_plan.predicted_memory_gb = mem.total_gb
            logger.info(
                f"Plan created: predicted memory {mem.total_gb:.2f} GB "
                f"(budget {mem.budget_gb:.2f} GB)"
            )
            # 量化前快照: 计划 + 预测内存 + 预测吞吐 + roofline
            self._current_arch = model_for_analysis
            self.metrics.report_pre_quant(model_for_analysis, self._current_plan)
            return "plan_ok"
        return None

    def _handle_quantizing(self) -> Optional[str]:
        if self._current_plan is None:
            return None

        # 量化的是微调后的模型 (如果有), 否则量化原始模型
        model_to_quantize = (
            self._finetuned_model_path
            or self.config.model.model_name_or_path
        )

        model_path = self.quant_engine.quantize(
            model_path=model_to_quantize,
            plan=self._current_plan,
            calib_data_dir=self.config.calib_data_dir,
        )
        self._current_artifact = ArtifactRecord(
            artifact_id=f"{self._current_cluster}_v{self.registry.next_version(self._current_cluster)}",
            cluster_id=self._current_cluster,
            version=self.registry.next_version(self._current_cluster),
            plan=self._current_plan,
            model_path=model_path,
            decision_log=[
                f"base_model: {self.config.model.model_name_or_path}",
                f"finetuned: {self._finetuned_model_path or 'none'}",
                f"strategy: {self.config.training.strategy}",
            ],
        )
        logger.info(f"Artifact built: {self._current_artifact.artifact_id}")
        # 量化后立即跑 KernelBench, 把实测延迟写进 LUT, 供下一轮 planner 用
        self._refresh_kernel_lut()
        # 量化后快照: artifact 文件大小 + LUT-aware 修正
        self.metrics.report_post_quant(
            self._current_arch, self._current_plan, self._current_artifact,
        )
        return "artifact_built"

    def _refresh_kernel_lut(self) -> None:
        """对当前 plan 涉及的 (M, N, K, bits, group) 跑微基准, 增量写 LUT."""
        if self._current_plan is None:
            return
        lut_path = self.config.hardware.kernel_lut_path
        if not lut_path:
            return
        try:
            existing = KernelBenchLUT.load(lut_path)
            before = len(existing.entries)
            lut = self.kernel_bench.sweep_for_plan(
                arch=self._current_arch,
                plan=self._current_plan,
                existing_lut=existing,
            )
            added = len(lut.entries) - before
            lut.save(lut_path)
            logger.info(
                f"KernelBench LUT updated: +{added} entries "
                f"(total {len(lut.entries)}) -> {lut_path}"
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"KernelBench sweep failed: {e}")

    def _handle_evaluating(self) -> Optional[str]:
        if self._current_artifact is None:
            return None
        prev_stable = self.registry.get_stable(self._current_cluster)
        baseline = prev_stable.eval_result if prev_stable else None
        eval_result = self.eval_runner.evaluate(
            self._current_artifact.model_path,
            baseline_result=baseline,
        )
        self._current_artifact.eval_result = eval_result
        if baseline and eval_result.task_scores:
            for task, score in eval_result.task_scores.items():
                prev = baseline.task_scores.get(task)
                if prev is not None:
                    logger.info(
                        f"Task '{task}' vs prev stable: {prev:.4f} -> {score:.4f}"
                    )
        ppl_ok = eval_result.ppl_delta <= self.config.governor.ppl_degradation_max
        mmlu_ok = eval_result.mmlu_drop <= self.config.governor.mmlu_drop_max
        if ppl_ok and mmlu_ok:
            logger.info("Floor evaluation passed.")
            return "floor_pass"
        logger.warning(f"Floor evaluation failed: ppl_delta={eval_result.ppl_delta:.4f}, mmlu_drop={eval_result.mmlu_drop:.2f}")
        return "floor_fail"

    def _handle_benchmarking(self) -> Optional[str]:
        if self._current_artifact is None:
            return None
        bench_result = self.bench.benchmark(self._current_artifact.model_path)
        self._current_artifact.bench_result = bench_result
        prev_stable = self.registry.get_stable(self._current_cluster)
        verdict = self.governor.judge(
            eval_result=self._current_artifact.eval_result,
            bench_result=bench_result,
            prev_stable=prev_stable,
        )
        self._current_artifact.verdict = verdict
        # 发布前快照: 评估 + 实测 bench + 闸门判决
        self.metrics.report_pre_publish(
            self._current_artifact.eval_result, bench_result, verdict,
        )
        if verdict.decision == "publish_canary":
            logger.info("Benchmark passed, publishing canary.")
            return "gain_ok"
        logger.warning(f"Benchmark failed: {verdict.reasons}")
        return "gain_fail"

    def _handle_attributing(self) -> Optional[str]:
        if self.fsm.retries_exhausted:
            logger.warning("Retries exhausted, giving up.")
            self._current_plan = None
            self._current_artifact = None
            self._finetuned_model_path = None
            return "give_up"
        logger.info(f"Attempting relaxation (retry {self.fsm._retry_count}).")
        return "relax_retry"

    def _handle_canary(self) -> Optional[str]:
        if self._current_artifact is None:
            return None
        self.registry.register(self._current_artifact)
        logger.info("Canary monitoring (M1: auto-pass).")
        return "ok"

    def _handle_stable(self) -> Optional[str]:
        if self._current_artifact is not None:
            self.registry.promote(self._current_artifact.artifact_id)
            logger.info(f"Promoted to stable: {self._current_artifact.artifact_id}")
            # 发布后快照: 最终决策 + 注册表状态
            self.metrics.report_post_publish(self._current_artifact, "promoted_to_stable")
        self._current_plan = None
        self._current_artifact = None
        self._finetuned_model_path = None
        return "done"

    def _handle_rolling_back(self) -> Optional[str]:
        if self._current_artifact is not None:
            self.registry.rollback(self._current_artifact.artifact_id)
            logger.warning(f"Rolled back: {self._current_artifact.artifact_id}")
            self.metrics.report_post_publish(self._current_artifact, "rolled_back")
        self._current_plan = None
        self._current_artifact = None
        self._finetuned_model_path = None
        return "done"
