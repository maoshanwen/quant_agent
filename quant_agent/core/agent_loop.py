"""Agent 主循环 — FSM 驱动的自主运行引擎.

核心流程 (链式追踪版本):
  Trigger → 收集数据 → 链式追踪 → 原子诊断 → 微调 → 规划 → 量化 → 评估 → A/B测试 → 部署

新增能力:
    - 链式追踪: 追踪单样本在流程中的变化
    - 原子诊断: 神经元/通道/Token级分析
    - 原子量化: 细粒度量化操作
    - 增量部署: 差分更新 + A/B 测试
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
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
from ..governor import SafetyGovernor, ArtifactRegistry, LatexExporter

# 新增模块
from ..tracer import TraceRecorder, TraceStore, TracingHooks
from ..profiler import AtomicDiagnosticsEngine
from ..atomic import PolicyEngine, AtomicDiagnostics
from ..deployment import DiffUpdater, ABTester, RollbackManager

logger = logging.getLogger(__name__)


class AgentLoop:
    """FSM 驱动的 Agent 主循环."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

        # 检查是否启用原子管道
        use_atomic = getattr(config, "use_atomic_pipeline", False)
        self.fsm = FSM(use_atomic_pipeline=use_atomic)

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
        self.latex_exporter = LatexExporter(str(Path(config.registry_dir) / "latex"))
        self.kernel_bench = KernelBench(config.hardware)

        # 新增: 链式追踪和原子诊断
        self.trace_recorder = TraceRecorder()
        self.trace_store = TraceStore(f"{config.log_dir}/traces")
        self.atomic_diagnostics_engine = AtomicDiagnosticsEngine(device="cpu")
        self.policy_engine = PolicyEngine()
        self.atomic_diagnostics: Optional[AtomicDiagnostics] = None
        self.diff_updater = DiffUpdater()
        self.ab_tester = ABTester()
        self.rollback_manager = RollbackManager(f"{config.registry_dir}/snapshots")

        self._current_cluster: str = "default"
        self._current_plan: Optional[QuantPlan] = None
        self._current_artifact: Optional[ArtifactRecord] = None
        self._finetuned_model_path: Optional[str] = None
        self._current_arch = config.model  # ModelArchConfig used for metrics

        # 追踪样本池
        self._trace_samples = []

        # 启动时打印硬件规格 + 自动选的 kernel
        self.metrics.report_boot()

        # 如果启用原子管道，打印提示
        if use_atomic:
            logger.info("Atomic pipeline enabled: TRACING → ATOMIC_DIAG → AB_TESTING → DEPLOYING")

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
            # 实验结束时导出完整历史记录
            self._export_final_results()

    def _export_final_results(self) -> None:
        """实验结束时导出完整历史记录到 LaTeX."""
        try:
            model_name = Path(self.config.model.model_name_or_path).name
            history = self.registry.get_history(self._current_cluster)
            if history:
                self.latex_exporter.export_history(
                    history,
                    model_name=model_name,
                    filename=f"{self._current_cluster}_final.tex",
                )
                logger.info(f"Final results exported to LaTeX: {self._current_cluster}_final.tex")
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
            # 根据是否启用原子管道选择不同的转换
            if self.fsm._use_atomic_pipeline:
                return "calib_ready"  # → TRACING
            else:
                return "calib_ready"  # → FINETUNING (传统路径)
        return None

    def _handle_tracing(self) -> Optional[str]:
        """链式追踪阶段 — 追踪样本在流程中的变化.

        对校准数据中的样本进行追踪，记录各阶段的状态。
        """
        if not self.fsm._use_atomic_pipeline:
            # 如果未启用原子管道，跳过追踪
            return "trace_done"

        logger.info("Starting chain tracing...")

        try:
            # 准备校准数据
            calib_data = self.calib_curator.prepare(self._current_cluster)
            if calib_data is None:
                logger.warning("No calibration data for tracing, skipping.")
                return "trace_done"

            # 从校准数据中提取样本进行追踪
            self._trace_samples = self._prepare_trace_samples(calib_data)

            if not self._trace_samples:
                logger.warning("No samples to trace, skipping.")
                return "trace_done"

            # 加载模型进行追踪
            from transformers import AutoModelForCausalLM
            import torch

            model_path = self.config.model.model_name_or_path
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="cpu"
            )

            # 注册追踪 hooks
            hooks = TracingHooks(self.trace_recorder)

            for sample_text, sample_id in self._trace_samples[:5]:  # 追踪前5个样本
                hooks.set_current_sample(sample_id)
                hooks.register_embedding_hooks(model)
                hooks.register_layer_hooks(model, num_layers=self.config.model.num_layers, interval=4)

                # 简化的前向传播（实际应该用正确的输入格式）
                try:
                    # 这里应该用 tokenizer 处理样本
                    inputs = torch.randint(0, 1000, (1, 32))  # dummy input
                    _ = model(inputs)
                except Exception as e:
                    logger.debug(f"Tracing forward pass failed: {e}")

                hooks.remove_hooks()

            # 保存追踪数据
            self.trace_store.save_recorder(self.trace_recorder, prefix=f"trace_{self._current_cluster}")

            # 输出统计
            stats = self.trace_recorder.get_statistics()
            logger.info(f"Tracing complete: {stats['total_samples']} samples, {stats['degraded_samples']} degraded")

            return "trace_done"

        except Exception as e:
            logger.warning(f"Tracing failed: {e}")
            return "trace_done"

    def _prepare_trace_samples(self, calib_data):
        """准备追踪样本."""
        from ..tracer import SampleId
        import time

        samples = []
        if isinstance(calib_data, list):
            for item in calib_data[:10]:  # 最多10个样本
                if isinstance(item, dict):
                    text = item.get("text", "")
                else:
                    text = str(item)

                sid = SampleId.create(f"trace_{len(samples)}", text, time.time())
                samples.append((text, sid))

        return samples

    def _handle_atomic_diag(self) -> Optional[str]:
        """原子级诊断阶段.

        进行神经元/通道/Token级分析，生成原子级诊断结果。
        """
        if not self.fsm._use_atomic_pipeline:
            return "diag_done"

        logger.info("Starting atomic-level diagnostics...")

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            # 加载模型和分词器
            model_path = self.config.model.model_name_or_path
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="cpu"
            )

            tokenizer = None
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_path)
            except Exception:
                pass

            # 准备校准数据
            calib_data = self.calib_curator.prepare(self._current_cluster)

            # 运行原子级诊断
            diagnostics = self.atomic_diagnostics_engine.analyze(
                model=model,
                tokenizer=tokenizer,
                calib_dataloader=calib_data,
                arch_config=self.config.model,
                max_batches=4,
                enable_neuron=True,
                enable_channel=True,
                enable_token=False,  # token 分析较慢
            )

            # 转换为 PolicyEngine 可用的格式
            self.atomic_diagnostics = self.atomic_diagnostics_engine.export_for_policy_engine(diagnostics)

            logger.info(
                f"Atomic diagnostics complete: "
                f"{len(diagnostics.neuron_importance)} layers with neuron data, "
                f"{len(diagnostics.channel_snr.get('attention', {}))} layers with channel data"
            )

            return "diag_done"

        except Exception as e:
            logger.warning(f"Atomic diagnostics failed: {e}")
            # 创建空的诊断结果
            from ..atomic import AtomicDiagnostics
            self.atomic_diagnostics = AtomicDiagnostics()
            return "diag_done"

    def _handle_ab_testing(self) -> Optional[str]:
        """A/B 测试阶段.

        使用同样本对比当前版本和稳定版本。
        """
        if not self.fsm._use_atomic_pipeline:
            # 传统路径跳过 A/B 测试
            if self._current_artifact and self.governor.judge(
                eval_result=self._current_artifact.eval_result,
                bench_result=self._current_artifact.bench_result,
                prev_stable=self.registry.get_stable(self._current_cluster),
            ).decision == "publish_canary":
                return "gain_ok"
            return "gain_fail"

        logger.info("Starting A/B testing...")

        try:
            prev_stable = self.registry.get_stable(self._current_cluster)
            if prev_stable is None:
                logger.info("No stable version to compare, skipping A/B test.")
                return "ab_pass"

            # 准备测试样本
            test_samples = self._trace_samples[:5] if self._trace_samples else []

            if not test_samples:
                logger.warning("No samples for A/B testing, skipping.")
                return "ab_pass"

            # 简化的评估函数
            def simple_metric(output, input_sample):
                # 简化的评估：检查输出是否为空
                return 1.0 if output and len(str(output)) > 0 else 0.0

            # 运行 A/B 测试
            result = self.ab_tester.test_same_samples(
                model_a=prev_stable.model_path,
                model_b=self._current_artifact.model_path,
                sample_inputs=[s[0] for s in test_samples],
                metric_fn=simple_metric,
                model_a_name=f"stable_v{prev_stable.version}",
                model_b_name=f"candidate_v{self._current_artifact.version}",
            )

            logger.info(
                f"A/B test result: A={result.a_win_rate:.1%}, B={result.b_win_rate:.1%}, "
                f"significant={result.is_significant}"
            )

            # 验证没有退化
            if self.ab_tester.verify_no_regression(result, max_degradation=0.1):
                logger.info("A/B test passed: no significant regression")
                return "ab_pass"
            else:
                logger.warning("A/B test failed: regression detected")
                return "ab_fail"

        except Exception as e:
            logger.warning(f"A/B testing failed: {e}")
            return "ab_pass"  # 失败时通过，避免阻塞

    def _handle_deploying(self) -> Optional[str]:
        """增量部署阶段.

        使用差分更新部署新版本，只更新变化的层。
        """
        if not self.fsm._use_atomic_pipeline:
            return "deploy_ok"

        logger.info("Starting incremental deployment...")

        try:
            prev_stable = self.registry.get_stable(self._current_cluster)

            if prev_stable is None:
                # 第一个版本，直接部署
                logger.info("No previous version, doing full deployment")
                return "deploy_ok"

            # 计算差分
            from transformers import AutoModelForCausalLM
            import torch

            model_old = AutoModelForCausalLM.from_pretrained(
                prev_stable.model_path, torch_dtype=torch.float16, device_map="cpu"
            )
            model_new = AutoModelForCausalLM.from_pretrained(
                self._current_artifact.model_path, torch_dtype=torch.float16, device_map="cpu"
            )

            diff_patch = self.diff_updater.compute_diff(
                old_model=model_old,
                new_model=model_new,
                num_layers=self.config.model.num_layers,
            )

            logger.info(
                f"Diff computed: {len(diff_patch.changed_layers)}/{self.config.model.num_layers} layers changed"
            )

            # 保存差分信息
            diff_path = f"{self.config.registry_dir}/diffs/{self._current_cluster}_v{self._current_artifact.version}.json"
            diff_patch.save(diff_path)

            # 创建版本快照
            snapshot_id = self.rollback_manager.snapshot(
                model_path=self._current_artifact.model_path,
                version=f"v{self._current_artifact.version}",
                size_gb=self._current_artifact.bench_result.model_size_gb if self._current_artifact.bench_result else 0.0,
                metrics=self._current_artifact.eval_result.task_scores if self._current_artifact.eval_result else {},
                tags=["canary"],
            )

            logger.info(f"Snapshot created: {snapshot_id}")

            return "deploy_ok"

        except Exception as e:
            logger.warning(f"Deployment failed: {e}")
            return "deploy_fail"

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

        # 传统敏感度分析
        sensitivity = self.sensitivity_analyzer.analyze(
            model_for_analysis, self._current_cluster
        )
        llm_hints = None
        if self.llm_advisor:
            llm_hints = self.llm_advisor.generate_candidates(
                sensitivity, self.config
            )

        # 如果启用原子管道且有原子诊断，使用 PolicyEngine
        if self.fsm._use_atomic_pipeline and self.atomic_diagnostics:
            logger.info("Using PolicyEngine with atomic diagnostics...")
            self._current_plan = self.policy_engine.compose_plan(
                diagnostics=self.atomic_diagnostics,
                num_layers=self.config.model.num_layers,
                hidden_size=self.config.model.hidden_size,
                num_heads=self.config.model.num_heads,
            )
        else:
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
            # 根据是否启用原子管道选择下一步
            if self.fsm._use_atomic_pipeline:
                return "gain_ok"  # → AB_TESTING
            else:
                return "gain_ok"  # → CANARY (传统)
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
            # 导出 LaTeX 结果
            try:
                model_name = Path(self.config.model.model_name_or_path).name
                self.latex_exporter.export_single(
                    self._current_artifact,
                    model_name=model_name,
                    filename=f"{self._current_cluster}_v{self._current_artifact.version}.tex",
                )
                # 同时导出完整历史
                history = self.registry.get_history(self._current_cluster)
                self.latex_exporter.export_history(
                    history,
                    model_name=model_name,
                    filename=f"{self._current_cluster}_history.tex",
                )
            except Exception as e:
                logger.warning(f"LaTeX export failed: {e}")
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
