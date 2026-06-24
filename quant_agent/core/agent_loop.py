"""Agent 主循环 — FSM 驱动的自主运行引擎.

核心流程:
  Trigger → 收集数据 → 微调(学习) → 规划量化 → 原子量化(+生命追踪) → 评估
  → 实测 → 发布

渐进压缩 (top-down 探索):
  从 initial_bits 出发 → 量化 + 追踪 → eval 通过 → 诊断哪些层可以继续压
  → 生成压缩 plan → 重新量化 → ... → 收敛 (所有层到 target 或不能再低)

失败修复 (bottom-up 补救):
  eval 失败 → 跳变检测 → 定向补救 (提 bits / 换方法 / smooth) → 重新量化
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Union

from ..config.schema import AgentConfig
from .fsm import FSM, State
from .types import (
    QuantPlan, AtomicQuantPlan, ArtifactRecord,
    DiagnosticReport, LayerDiagnostic, NeuronDiagnostic,
)
from ..world import WorldModel, IterationTrigger, TaskRouter
from ..profiler.sensitivity import SensitivityAnalyzer
from ..profiler.memory_calc import compute_total_memory
from ..profiler.hardware_metrics import MetricsReporter
from ..profiler.kernel_bench import KernelBench, KernelBenchLUT
from ..profiler.lifecycle_tracer import LifecycleTrace
from ..profiler.jump_detector import JumpDetector
from ..planner.deterministic import DeterministicPlanner
from ..planner.llm_advisor import LLMAdvisor
from ..executor import QuantEngine, CalibCurator, Trainer
from ..evaluator import EvalRunner, HardwareBench
from ..governor import SafetyGovernor, ArtifactRegistry
from ..atomic import AtomicPolicyEngine, AtomicQuantizer

logger = logging.getLogger(__name__)


class AgentLoop:
    """FSM 驱动的 Agent 主循环."""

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
        self.kernel_bench = KernelBench(config.hardware)

        # 原子量化子系统
        self.atomic_policy = AtomicPolicyEngine(config.atomic)
        self.atomic_quantizer = AtomicQuantizer(config.atomic)
        self.jump_detector = JumpDetector(method=config.atomic.jump_detection_method)

        self._current_cluster: str = "default"
        self._current_plan: Optional[Union[QuantPlan, AtomicQuantPlan]] = None
        self._current_artifact: Optional[ArtifactRecord] = None
        self._finetuned_model_path: Optional[str] = None
        self._current_arch = config.model
        # 原子量化闭环状态
        self._lifecycle_trace: Optional[LifecycleTrace] = None
        self._diagnostic_report: Optional[DiagnosticReport] = None
        self._sensitivity_cache: Optional[list] = None
        self._tried_fixes: set[str] = set()
        # 渐进压缩状态
        self._compress_count: int = 0
        self._compress_mode: bool = False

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
        # 归因后的修正计划 — 跳过重新规划
        if self._current_plan is not None:
            logger.info("Using revised plan from attribution, skipping re-planning.")
            return "plan_ok"

        model_for_analysis = self.config.model
        if self._finetuned_model_path:
            from ..profiler.model_arch import parse_hf_config
            parsed = parse_hf_config(self._finetuned_model_path)
            if parsed:
                model_for_analysis = parsed

        sensitivity = self.sensitivity_analyzer.analyze(
            model_for_analysis, self._current_cluster
        )
        self._sensitivity_cache = sensitivity

        # 原子量化路径
        model_path = (
            self._finetuned_model_path
            or self.config.model.model_name_or_path
        )
        self._current_plan = self.atomic_policy.plan(
            model_path=model_path,
            sensitivity=sensitivity,
            hardware=self.config.hardware,
        )

        if self._current_plan is not None:
            self._current_arch = model_for_analysis
            logger.info(
                f"Atomic plan created: {len(self._current_plan.layers)} layers"
            )
            return "plan_ok"
        return None

    def _handle_quantizing(self) -> Optional[str]:
        if self._current_plan is None:
            return None

        model_to_quantize = (
            self._finetuned_model_path
            or self.config.model.model_name_or_path
        )

        # 原子量化 + 生命追踪
        model_path, trace = self.atomic_quantizer.quantize(
            model_path=model_to_quantize,
            plan=self._current_plan,
            calib_data_dir=self.config.calib_data_dir,
        )
        self._lifecycle_trace = trace

        self._current_artifact = ArtifactRecord(
            artifact_id=f"{self._current_cluster}_v{self.registry.next_version(self._current_cluster)}",
            cluster_id=self._current_cluster,
            version=self.registry.next_version(self._current_cluster),
            plan=None,
            model_path=model_path,
            decision_log=[
                f"base_model: {self.config.model.model_name_or_path}",
                f"finetuned: {self._finetuned_model_path or 'none'}",
                f"strategy: {self.config.training.strategy}",
                f"atomic_plan: {self._current_plan.plan_id}",
                f"atomic_source: {self._current_plan.source}",
            ],
        )
        logger.info(f"Artifact built: {self._current_artifact.artifact_id}")
        self._refresh_kernel_lut()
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

        if not (ppl_ok and mmlu_ok):
            logger.warning(
                f"Floor evaluation failed: ppl_delta={eval_result.ppl_delta:.4f}, "
                f"mmlu_drop={eval_result.mmlu_drop:.2f}"
            )
            self._compress_mode = False
            return "floor_fail"

        if self._can_compress_further():
            self._compress_count += 1
            self._compress_mode = True
            logger.info(
                f"Eval passed (compress iter {self._compress_count}/"
                f"{self.config.atomic.max_compress_iterations}), "
                f"attempting progressive compression"
            )
            return "floor_pass_compress"

        logger.info("Floor evaluation passed, converged.")
        return "floor_pass"

    def _can_compress_further(self) -> bool:
        """检查是否还有层可以继续压缩 (快速预判, 不跑 JumpDetector)."""
        cfg = self.config.atomic
        if self._compress_count >= cfg.max_compress_iterations:
            return False
        if self._current_plan is None or self._lifecycle_trace is None:
            return False
        for layer_plan in self._current_plan.layers:
            if layer_plan.base_bits > cfg.target_bits:
                return True
        return False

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

    def _handle_diagnosing(self) -> Optional[str]:
        """诊断阶段 — 两种模式.

        渐进压缩模式 (compress_mode=True):
          eval 通过, 生成压缩 plan → 直接去 PLANNING (不经 ATTRIBUTING)

        失败修复模式 (compress_mode=False):
          eval 失败, 跳变检测 + 误差分析 → 去 ATTRIBUTING 做定向补救
        """
        if self._compress_mode:
            return self._diagnose_compress()
        return self._diagnose_failure()

    def _diagnose_compress(self) -> str:
        """渐进压缩: 跑 JumpDetector, 没跳变的层继续压, 有异常神经元的加 protect_mask."""
        self._compress_mode = False

        if self._lifecycle_trace is None or self._current_plan is None:
            logger.info("No trace/plan for compression, skipping.")
            return "diagnosed"

        jumps = self.jump_detector.detect(self._lifecycle_trace)
        jump_layer_set = {j.layer_idx for j in jumps}

        # 收集所有层的 per-neuron 异常: 跳变层的跳变神经元 + 非跳变层的异常神经元
        # 跳变层也压, 但跳变神经元用 protect_mask 保护
        neuron_jumps_by_layer: dict[int, list[int]] = {}
        jump_by_layer = {j.layer_idx: j for j in jumps}
        snap_by_layer = {s.layer_idx: s for s in self._lifecycle_trace.snapshots}

        for layer_idx, snap in snap_by_layer.items():
            risky: list[int] = []

            # 跳变层: 直接从 JumpEvent.neuron_jumps 取跳变神经元
            jump_event = jump_by_layer.get(layer_idx)
            if jump_event and jump_event.neuron_jumps:
                risky.extend(nj.neuron_idx for nj in jump_event.neuron_jumps)

            # 非跳变层 (或跳变层的额外异常): 扫 per-neuron 信号
            if snap.per_neuron_weight_mse:
                all_errors: list[float] = []
                for errs in snap.per_neuron_weight_mse.values():
                    all_errors.extend(errs)
                if all_errors:
                    nj = self.jump_detector.detect_neuron_jumps(all_errors)
                    existing = set(risky)
                    risky.extend(n.neuron_idx for n in nj if n.neuron_idx not in existing)
            if snap.per_dim_activation_mse:
                nj = self.jump_detector.detect_neuron_jumps(snap.per_dim_activation_mse)
                existing = set(risky)
                risky.extend(n.neuron_idx for n in nj if n.neuron_idx not in existing)

            if risky:
                neuron_jumps_by_layer[layer_idx] = risky

        compressed = self.atomic_policy.plan_compress(
            current_plan=self._current_plan,
            jump_layers=jump_layer_set,
            tried_fixes=self._tried_fixes,
            neuron_jumps_by_layer=neuron_jumps_by_layer if neuron_jumps_by_layer else None,
        )

        actually_compressed = 0
        for old, new in zip(self._current_plan.layers, compressed.layers):
            if new.base_bits < old.base_bits:
                self._tried_fixes.add(
                    f"{old.layer_idx}:compress_to_{new.base_bits}"
                )
                actually_compressed += 1

        self._current_plan = compressed
        self._lifecycle_trace = None

        if actually_compressed == 0:
            logger.info(
                f"Progressive compression (iter {self._compress_count}): "
                f"all {len(jump_layer_set)} jumpable layers held, nothing to compress"
            )
            return "diagnosed"

        bits_dist = {}
        for l in compressed.layers:
            bits_dist[l.base_bits] = bits_dist.get(l.base_bits, 0) + 1

        logger.info(
            f"Progressive compression (iter {self._compress_count}): "
            f"{actually_compressed} layers compressed, "
            f"{len(jump_layer_set)} held (jumps), bits={bits_dist}"
        )
        return "compress"

    def _diagnose_failure(self) -> str:
        """失败诊断: 跳变检测 + per-neuron 误差归因."""
        if self._lifecycle_trace is None:
            logger.info("No lifecycle trace available, skipping diagnosis.")
            self._diagnostic_report = None
            return "diagnosed"

        jumps = self.jump_detector.detect(self._lifecycle_trace)
        jump_by_layer = {j.layer_idx: j for j in jumps}

        layer_diagnostics = []
        jump_layer_set = {j.layer_idx for j in jumps}
        error_threshold = (
            sum(self._lifecycle_trace.error_curve)
            / max(len(self._lifecycle_trace.error_curve), 1)
            * 2.0
        )

        high_error_layers = []
        compressible_layers = []

        for snap in self._lifecycle_trace.snapshots:
            jump_event = jump_by_layer.get(snap.layer_idx)
            is_jump = snap.layer_idx in jump_layer_set

            if snap.activation_mse > error_threshold:
                high_error_layers.append(snap.layer_idx)

            if not is_jump and snap.layer_idx not in high_error_layers:
                compressible_layers.append(snap.layer_idx)

            # per-neuron 归因: 从 JumpEvent.neuron_jumps 填充 top_error_neurons
            top_neurons: list[NeuronDiagnostic] = []
            if jump_event and jump_event.neuron_jumps:
                for nj in jump_event.neuron_jumps[:20]:
                    top_neurons.append(NeuronDiagnostic(
                        neuron_idx=nj.neuron_idx,
                        quant_error_contribution=nj.error,
                        weight_mse=nj.error,
                        is_jump=True,
                    ))

            action = "ok"
            if is_jump and top_neurons:
                action = "protect_neurons"
            elif is_jump and snap.activation_mse > 0:
                action = "bump_bits"
            elif (snap.kv_key_mse + snap.kv_value_mse) / 2 > 0.01:
                action = "bump_kv"
            elif snap.param_perturbation > 0.1:
                action = "switch_method"
            elif snap.activation_mse > error_threshold:
                action = "add_smooth"

            layer_diagnostics.append(LayerDiagnostic(
                layer_idx=snap.layer_idx,
                activation_mse=snap.activation_mse,
                activation_cosine=snap.activation_cosine,
                kv_key_mse=snap.kv_key_mse,
                kv_value_mse=snap.kv_value_mse,
                param_perturbation=snap.param_perturbation,
                error_gradient=jump_event.error_gradient if jump_event else 0.0,
                is_jump=is_jump,
                jump_severity=jump_event.severity if jump_event else 0.0,
                top_error_neurons=top_neurons,
                recommended_action=action,
            ))

        self._diagnostic_report = DiagnosticReport(
            layer_diagnostics=layer_diagnostics,
            jump_layers=sorted(jump_layer_set),
            high_error_layers=high_error_layers,
            compressible_layers=sorted(compressible_layers),
            overall_activation_error=(
                sum(self._lifecycle_trace.error_curve)
                / max(len(self._lifecycle_trace.error_curve), 1)
            ),
            overall_kv_drift=(
                sum(self._lifecycle_trace.kv_drift_curve)
                / max(len(self._lifecycle_trace.kv_drift_curve), 1)
            ),
            overall_param_perturbation=(
                sum(self._lifecycle_trace.param_perturb_curve)
                / max(len(self._lifecycle_trace.param_perturb_curve), 1)
            ),
        )

        total_neurons = sum(
            len(d.top_error_neurons) for d in layer_diagnostics
        )
        logger.info(
            f"Diagnosis complete: {len(jumps)} jumps ({total_neurons} neurons), "
            f"{len(high_error_layers)} high-error, "
            f"{len(compressible_layers)} compressible"
        )
        return "diagnosed"

    def _handle_attributing(self) -> Optional[str]:
        """归因阶段 — 基于诊断证据修正量化策略."""
        if self.fsm.retries_exhausted:
            logger.warning("Retries exhausted, giving up.")
            self._reset_iteration_state()
            return "give_up"

        report = self._diagnostic_report
        if report is None or (not report.jump_layers and not report.high_error_layers):
            logger.info("No actionable diagnostics, retrying with same plan.")
            self._current_plan = None
            return "relax_retry"

        model_path = (
            self._finetuned_model_path
            or self.config.model.model_name_or_path
        )

        revised = self.atomic_policy.plan(
            model_path=model_path,
            sensitivity=self._sensitivity_cache or [],
            hardware=self.config.hardware,
            diagnostics=report,
            tried_fixes=self._tried_fixes,
        )

        for action in report.remediation_actions:
            self._tried_fixes.add(f"{action.layer_idx}:{action.action}")

        self._current_plan = revised
        self._diagnostic_report = None
        self._lifecycle_trace = None

        logger.info(
            f"Attribution done (retry {self.fsm._retry_count}): "
            f"revised plan {revised.plan_id}, "
            f"{len(report.remediation_actions)} fixes applied, "
            f"{len(self._tried_fixes)} total fixes tried"
        )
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
            self.metrics.report_post_publish(self._current_artifact, "promoted_to_stable")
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
        """清除一轮迭代的所有中间状态."""
        self._current_plan = None
        self._current_artifact = None
        self._finetuned_model_path = None
        self._lifecycle_trace = None
        self._diagnostic_report = None
        self._sensitivity_cache = None
        self._tried_fixes.clear()
        self._compress_count = 0
        self._compress_mode = False
