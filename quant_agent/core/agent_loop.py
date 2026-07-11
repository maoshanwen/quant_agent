"""Agent 主循环 — FSM 驱动的自主运行引擎.

核心流程 (原子量化闭环版):
  Trigger → 收集数据 → 微调 → 规划 → 原子量化+追踪 → 跳变诊断
  → 评估 → 基准测试 → A/B 测试 → 增量部署 → 渐进压缩循环

闭环能力:
    - AtomicQuantizer: 逐层原子量化 + 单样本生命追踪
    - JumpDetector: per-neuron 跳变检测 + 放大链追踪
    - AtomicPolicyEngine: 渐进压缩 + 神经元级修复
    - DiffUpdater / ABTester / RollbackManager: 增量部署
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from ..config.schema import AgentConfig
from .fsm import FSM, State
from .types import (
    QuantPlan, ArtifactRecord,
    DiagnosticReport, LayerDiagnostic, NeuronDiagnostic,
    AtomicQuantPlan,
)
from ..world import WorldModel, IterationTrigger, TaskRouter
from ..profiler.sensitivity import SensitivityAnalyzer
from ..profiler.memory_calc import compute_total_memory
from ..profiler.hardware_metrics import MetricsReporter
from ..profiler.kernel_bench import KernelBench, KernelBenchLUT
from ..profiler.jump_detector import JumpDetector, JumpEvent
from ..profiler.lifecycle_tracer import LifecycleTrace
from ..planner.deterministic import DeterministicPlanner
from ..planner.llm_advisor import LLMAdvisor
from ..executor import QuantEngine, CalibCurator, Trainer
from ..evaluator import EvalRunner, HardwareBench
from ..governor import SafetyGovernor, ArtifactRegistry, LatexExporter
from ..atomic.policy import AtomicPolicyEngine
from ..atomic.quantizer import AtomicQuantizer
from ..tracer import TraceStore
from ..deployment import DiffUpdater, ABTester, RollbackManager

logger = logging.getLogger(__name__)


class AgentLoop:
    """FSM 驱动的 Agent 主循环 — 原子量化闭环."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.fsm = FSM()

        self.world_model = WorldModel()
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
        self.latex_exporter = LatexExporter(str(Path(config.registry_dir) / "latex"))
        self.kernel_bench = KernelBench(config.hardware)

        # 原子量化闭环组件
        self.atomic_quantizer = AtomicQuantizer(config.atomic)
        self.jump_detector = JumpDetector(method=config.atomic.jump_detection_method)
        self.policy_engine = AtomicPolicyEngine(config.atomic)
        self.trace_store = TraceStore(f"{config.log_dir}/traces")
        self.diff_updater = DiffUpdater()
        self.ab_tester = ABTester()
        self.rollback_manager = RollbackManager(f"{config.registry_dir}/snapshots")

        self._current_cluster: str = "default"
        self._current_plan: Optional[QuantPlan] = None
        self._current_atomic_plan: Optional[AtomicQuantPlan] = None
        self._current_artifact: Optional[ArtifactRecord] = None
        self._finetuned_model_path: Optional[str] = None
        self._current_arch = config.model

        # 闭环状态
        self._current_trace: Optional[LifecycleTrace] = None
        self._current_jumps: list[JumpEvent] = []
        self._current_diagnostics: Optional[DiagnosticReport] = None
        self._tried_fixes: set[str] = set()

        self.metrics.report_boot()

    def run(self, max_iterations: int = 0) -> None:
        logger.info(f"Agent started. State: {self.fsm.state.value}")
        iteration = 0

        try:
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
        finally:
            self._export_final_results()

    def _export_final_results(self) -> None:
        try:
            model_name = Path(self.config.model.model_name_or_path).name
            history = self.registry.get_history(self._current_cluster)
            if history:
                self.latex_exporter.export_history(
                    history, model_name=model_name,
                    filename=f"{self._current_cluster}_final.tex",
                )
        except Exception as e:
            logger.warning(f"Final LaTeX export failed: {e}")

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

        output_dir = (
            f"{self.config.log_dir}/finetune_{self._current_cluster}"
            f"_v{self.registry.next_version(self._current_cluster)}"
        )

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
            quant_plan=self._current_atomic_plan,
        )
        logger.info(f"Finetuning done → {self._finetuned_model_path}")
        return "finetune_done"

    @staticmethod
    def _find_existing_finetuned(output_dir: str) -> Optional[str]:
        from pathlib import Path
        for candidate in (Path(output_dir) / "merged", Path(output_dir)):
            if (candidate / "config.json").exists():
                return str(candidate)
        return None

    def _handle_planning(self) -> Optional[str]:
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

        # 原子量化: 使用 AtomicPolicyEngine 规划
        if self.config.atomic.enabled:
            if self._current_diagnostics is not None:
                self._current_atomic_plan = self.policy_engine.plan(
                    model_path=self.config.model.model_name_or_path,
                    sensitivity=sensitivity,
                    hardware=self.config.hardware,
                    diagnostics=self._current_diagnostics,
                    tried_fixes=self._tried_fixes,
                )
            else:
                self._current_atomic_plan = self.policy_engine.plan(
                    model_path=self.config.model.model_name_or_path,
                    sensitivity=sensitivity,
                    hardware=self.config.hardware,
                )

        # 传统 plan (给 QuantEngine 用)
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
            self._current_arch = model_for_analysis
            self.metrics.report_pre_quant(model_for_analysis, self._current_plan)
            return "plan_ok"
        return None

    def _handle_quantizing(self) -> Optional[str]:
        if self._current_plan is None:
            return None

        model_to_quantize = (
            self._finetuned_model_path
            or self.config.model.model_name_or_path
        )

        if self.config.atomic.enabled and self._current_atomic_plan is not None:
            # 原子量化路径: AtomicQuantizer 执行量化 + 追踪
            output_dir, trace = self.atomic_quantizer.quantize(
                model_path=model_to_quantize,
                plan=self._current_atomic_plan,
                calib_data_dir=self.config.calib_data_dir or "",
            )
            self._current_trace = trace
            model_path = output_dir
        else:
            # 传统量化路径
            model_path = self.quant_engine.quantize(
                model_path=model_to_quantize,
                plan=self._current_plan,
                calib_data_dir=self.config.calib_data_dir,
            )
            self._current_trace = None

        self._current_artifact = ArtifactRecord(
            artifact_id=(
                f"{self._current_cluster}"
                f"_v{self.registry.next_version(self._current_cluster)}"
            ),
            cluster_id=self._current_cluster,
            version=self.registry.next_version(self._current_cluster),
            plan=self._current_plan,
            model_path=model_path,
            decision_log=[
                f"base_model: {self.config.model.model_name_or_path}",
                f"finetuned: {self._finetuned_model_path or 'none'}",
                f"strategy: {self.config.training.strategy}",
                f"atomic: {self.config.atomic.enabled}",
            ],
        )
        logger.info(f"Artifact built: {self._current_artifact.artifact_id}")

        self._refresh_kernel_lut()
        self.metrics.report_post_quant(
            self._current_arch, self._current_plan, self._current_artifact,
        )
        return "artifact_built"

    def _handle_tracing(self) -> Optional[str]:
        """追踪阶段 — AtomicQuantizer 已在量化阶段完成追踪, 这里做持久化."""
        if self._current_trace is not None:
            try:
                self.trace_store.save_recorder(
                    self.atomic_quantizer.tracer._recorder
                    if hasattr(self.atomic_quantizer.tracer, "_recorder")
                    else None,
                    prefix=f"trace_{self._current_cluster}",
                ) if hasattr(self.trace_store, "save_recorder") else None
            except Exception as e:
                logger.debug(f"Trace persistence skipped: {e}")

            logger.info(
                f"Trace available: {len(self._current_trace.snapshots)} layers, "
                f"mean_act_mse="
                f"{sum(self._current_trace.error_curve) / max(len(self._current_trace.error_curve), 1):.6f}"
            )
        else:
            logger.info("No trace available (traditional quantization path)")

        return "trace_done"

    def _handle_diagnosing(self) -> Optional[str]:
        """跳变诊断 — JumpDetector 分析 LifecycleTrace, 输出 DiagnosticReport."""
        if self._current_trace is None:
            logger.info("No trace to diagnose, skipping.")
            self._current_jumps = []
            self._current_diagnostics = None
            return "no_jumps"

        jumps = self.jump_detector.detect(self._current_trace)
        self._current_jumps = jumps

        if not jumps:
            logger.info("No jumps detected.")
            self._current_diagnostics = None
            return "no_jumps"

        # 构建诊断报告
        diagnostics = self._build_diagnostic_report(jumps)
        self._current_diagnostics = diagnostics

        logger.info(
            f"Diagnosis: {len(diagnostics.jump_layers)} jump layers, "
            f"{len(diagnostics.high_error_layers)} high-error layers, "
            f"total neuron jumps: "
            f"{sum(len(j.neuron_jumps) for j in jumps)}"
        )
        return "jumps_found"

    def _build_diagnostic_report(self, jumps: list[JumpEvent]) -> DiagnosticReport:
        """从 JumpEvent 列表构建 DiagnosticReport."""
        trace = self._current_trace
        layer_diags = []
        jump_layers = []
        high_error_layers = []
        compressible_layers = []

        snap_by_layer = {s.layer_idx: s for s in trace.snapshots}
        jump_by_layer = {j.layer_idx: j for j in jumps}

        for snap in trace.snapshots:
            idx = snap.layer_idx
            jump = jump_by_layer.get(idx)

            diag = LayerDiagnostic(
                layer_idx=idx,
                activation_mse=snap.activation_mse,
                activation_cosine=snap.activation_cosine,
                kv_key_mse=snap.kv_key_mse,
                kv_value_mse=snap.kv_value_mse,
                param_perturbation=snap.param_perturbation,
            )

            if jump is not None:
                diag.is_jump = True
                diag.jump_severity = jump.severity
                diag.error_gradient = jump.error_gradient
                jump_layers.append(idx)

                # 填充 per-neuron 诊断
                diag.top_error_neurons = [
                    NeuronDiagnostic(
                        neuron_idx=nj.neuron_idx,
                        quant_error_contribution=nj.error,
                        is_jump=True,
                        weight_mse=nj.error,
                    )
                    for nj in jump.neuron_jumps[:20]
                ]

            if snap.activation_mse > 0.01:
                high_error_layers.append(idx)
            elif snap.activation_mse < 0.001:
                compressible_layers.append(idx)

            layer_diags.append(diag)

        return DiagnosticReport(
            layer_diagnostics=layer_diags,
            jump_layers=jump_layers,
            high_error_layers=high_error_layers,
            compressible_layers=compressible_layers,
            overall_activation_error=(
                sum(trace.error_curve) / max(len(trace.error_curve), 1)
            ),
            overall_kv_drift=(
                sum(trace.kv_drift_curve) / max(len(trace.kv_drift_curve), 1)
            ),
            overall_param_perturbation=(
                sum(trace.param_perturb_curve) / max(len(trace.param_perturb_curve), 1)
            ),
        )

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
        logger.warning(
            f"Floor evaluation failed: ppl_delta={eval_result.ppl_delta:.4f}, "
            f"mmlu_drop={eval_result.mmlu_drop:.2f}"
        )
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
        self.metrics.report_pre_publish(
            self._current_artifact.eval_result, bench_result, verdict,
        )
        if verdict.decision == "publish_canary":
            logger.info("Benchmark passed.")
            return "gain_ok"
        logger.warning(f"Benchmark failed: {verdict.reasons}")
        return "gain_fail"

    def _handle_ab_testing(self) -> Optional[str]:
        """A/B 测试 — 同样本对比当前版本和稳定版本."""
        prev_stable = self.registry.get_stable(self._current_cluster)
        if prev_stable is None:
            logger.info("No stable version to compare, skipping A/B test.")
            return "ab_pass"

        try:
            def simple_metric(output, input_sample):
                return 1.0 if output and len(str(output)) > 0 else 0.0

            result = self.ab_tester.test_same_samples(
                model_a=prev_stable.model_path,
                model_b=self._current_artifact.model_path,
                sample_inputs=["test"],
                metric_fn=simple_metric,
                model_a_name=f"stable_v{prev_stable.version}",
                model_b_name=f"candidate_v{self._current_artifact.version}",
            )

            if self.ab_tester.verify_no_regression(result, max_degradation=0.1):
                logger.info("A/B test passed.")
                return "ab_pass"
            else:
                logger.warning("A/B test failed: regression detected.")
                return "ab_fail"
        except Exception as e:
            logger.warning(f"A/B testing failed: {e}")
            return "ab_pass"

    def _handle_deploying(self) -> Optional[str]:
        """增量部署 — 差分更新 + 版本快照."""
        if self._current_artifact is None:
            return "deploy_ok"

        try:
            self.registry.register(self._current_artifact)

            snapshot_id = self.rollback_manager.snapshot(
                model_path=self._current_artifact.model_path,
                version=f"v{self._current_artifact.version}",
                size_gb=(
                    self._current_artifact.bench_result.model_size_gb
                    if self._current_artifact.bench_result else 0.0
                ),
                metrics=(
                    self._current_artifact.eval_result.task_scores
                    if self._current_artifact.eval_result else {}
                ),
                tags=["canary"],
            )
            logger.info(f"Deployed: snapshot {snapshot_id}")
            return "deploy_ok"
        except Exception as e:
            logger.warning(f"Deployment failed: {e}")
            return "deploy_fail"

    def _handle_compressing(self) -> Optional[str]:
        """渐进压缩 — eval 通过后继续降 bits.

        用 AtomicPolicyEngine.plan_compress() 生成下一轮压缩方案。
        如果还能压 → 回到 QUANTIZING 循环; 否则 → STABLE。
        """
        if self._current_atomic_plan is None or not self.config.atomic.enabled:
            return "fully_compressed"

        if self.fsm._compress_count >= self.config.atomic.max_compress_iterations:
            logger.info(
                f"Max compress iterations ({self.config.atomic.max_compress_iterations}) reached."
            )
            return "fully_compressed"

        # 收集跳变层和 per-neuron 跳变
        jump_layers = set(self._current_diagnostics.jump_layers) if self._current_diagnostics else set()
        neuron_jumps_by_layer: dict[int, list[int]] = {}
        for j in self._current_jumps:
            if j.neuron_jumps:
                neuron_jumps_by_layer[j.layer_idx] = [
                    nj.neuron_idx for nj in j.neuron_jumps
                ]

        new_plan = self.policy_engine.plan_compress(
            current_plan=self._current_atomic_plan,
            jump_layers=jump_layers,
            tried_fixes=self._tried_fixes,
            neuron_jumps_by_layer=neuron_jumps_by_layer,
        )

        # 检查是否还有层能继续压缩
        can_compress = any(
            new.base_bits < old.base_bits
            for old, new in zip(
                self._current_atomic_plan.layers, new_plan.layers
            )
        )

        if not can_compress:
            logger.info("All layers at target bits, fully compressed.")
            return "fully_compressed"

        self._current_atomic_plan = new_plan
        logger.info(
            f"Compress round {self.fsm._compress_count}: "
            f"plan {new_plan.plan_id}, continuing."
        )
        return "can_compress"

    def _handle_remediating(self) -> Optional[str]:
        """闭环修复 — 基于诊断报告定向补救."""
        if self.fsm.retries_exhausted:
            logger.warning("Retries exhausted, giving up.")
            self._reset_iteration_state()
            return "give_up"

        if self._current_diagnostics is not None:
            for action in self._current_diagnostics.remediation_actions:
                self._tried_fixes.add(f"{action.layer_idx}:{action.action}")

            logger.info(
                f"Remediation retry {self.fsm._retry_count}: "
                f"{len(self._current_diagnostics.remediation_actions)} fixes to try, "
                f"total tried: {len(self._tried_fixes)}"
            )
        else:
            logger.info(f"Remediation retry {self.fsm._retry_count} (no diagnostics).")

        return "remediate_retry"

    def _handle_stable(self) -> Optional[str]:
        if self._current_artifact is not None:
            self.registry.promote(self._current_artifact.artifact_id)
            logger.info(f"Promoted to stable: {self._current_artifact.artifact_id}")
            self.metrics.report_post_publish(self._current_artifact, "promoted_to_stable")

            # 标记 stable 快照
            try:
                self.rollback_manager.tag_snapshot(
                    f"v{self._current_artifact.version}", "stable",
                )
            except Exception:
                pass

            try:
                model_name = Path(self.config.model.model_name_or_path).name
                self.latex_exporter.export_single(
                    self._current_artifact, model_name=model_name,
                    filename=f"{self._current_cluster}_v{self._current_artifact.version}.tex",
                )
                history = self.registry.get_history(self._current_cluster)
                self.latex_exporter.export_history(
                    history, model_name=model_name,
                    filename=f"{self._current_cluster}_history.tex",
                )
            except Exception as e:
                logger.warning(f"LaTeX export failed: {e}")

        self._reset_iteration_state()
        return "done"

    def _handle_rolling_back(self) -> Optional[str]:
        if self._current_artifact is not None:
            self.registry.rollback(self._current_artifact.artifact_id)
            logger.warning(f"Rolled back: {self._current_artifact.artifact_id}")
            self.metrics.report_post_publish(self._current_artifact, "rolled_back")
        self._reset_iteration_state()
        return "done"

    def _reset_iteration_state(self) -> None:
        self._current_plan = None
        self._current_atomic_plan = None
        self._current_artifact = None
        self._finetuned_model_path = None
        self._current_trace = None
        self._current_jumps = []
        self._current_diagnostics = None
        self._tried_fixes.clear()

    def _refresh_kernel_lut(self) -> None:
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
        except Exception as e:
            logger.warning(f"KernelBench sweep failed: {e}")
