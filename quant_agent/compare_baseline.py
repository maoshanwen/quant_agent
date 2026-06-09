"""Baseline vs Agent 量化模型对比实验.

对比组:
  A. 直接量化: 原始 Qwen3-8B → bnb_nf4 (无 QLoRA 微调)
  B. Agent 量化: QLoRA 微调后 → bnb_nf4 (registry stable 或最新产物)

在同一评测集上比较任务指标、PPL、推理速度。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .config.loader import load_config
from .config.schema import AgentConfig
from .core.types import LayerQuantSpec, ModifierConfig
from .evaluator.eval_runner import EvalRunner
from .evaluator.hardware_bench import HardwareBench
from .evaluator.task_eval import TaskEvaluator, TaskEvalResult
from .executor.modifiers.bnb_modifier import BnBNF4Modifier

logger = logging.getLogger(__name__)


@dataclass
class ModelCompareMetrics:
    label: str
    model_path: str
    task: TaskEvalResult = field(default_factory=TaskEvalResult)
    ppl: float = 0.0
    decode_tok_per_s: float = 0.0
    peak_memory_gb: float = 0.0


@dataclass
class CompareReport:
    baseline: ModelCompareMetrics
    agent: ModelCompareMetrics
    eval_data: str
    max_samples: int
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        def _metrics(m: ModelCompareMetrics) -> dict:
            d = asdict(m.task)
            return {
                "label": m.label,
                "model_path": m.model_path,
                "task": d,
                "ppl": m.ppl,
                "decode_tok_per_s": m.decode_tok_per_s,
                "peak_memory_gb": m.peak_memory_gb,
            }

        return {
            "baseline": _metrics(self.baseline),
            "agent": _metrics(self.agent),
            "eval_data": self.eval_data,
            "max_samples": self.max_samples,
            "created_at": self.created_at,
            "summary": self.summary(),
        }

    def summary(self) -> dict:
        b_task, a_task = self.baseline.task, self.agent.task
        return {
            "overall_delta": a_task.overall_score - b_task.overall_score,
            "intent_delta": a_task.intent_accuracy - b_task.intent_accuracy,
            "device_delta": a_task.device_accuracy - b_task.device_accuracy,
            "slot_f1_delta": a_task.slot_f1 - b_task.slot_f1,
            "ppl_delta": self.agent.ppl - self.baseline.ppl,
            "decode_tok_per_s_delta": self.agent.decode_tok_per_s - self.baseline.decode_tok_per_s,
            "agent_wins_overall": a_task.overall_score > b_task.overall_score,
        }


class BaselineCompareRunner:
    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.eval_runner = EvalRunner(config.eval)
        self.bench = HardwareBench(config.hardware)

    def resolve_baseline_model(self, output_dir: Path, force_requant: bool) -> str:
        marker = output_dir / "config.json"
        if marker.exists() and not force_requant:
            logger.info(f"Reusing cached baseline quant model: {output_dir}")
            return str(output_dir)

        base = self.config.model.model_name_or_path
        if not base or not Path(base).exists():
            raise FileNotFoundError(f"Base model not found: {base}")

        logger.info(f"Quantizing baseline (direct bnb_nf4): {base}")
        output_dir.mkdir(parents=True, exist_ok=True)
        modifier = BnBNF4Modifier()
        modifier.initialize(base, ModifierConfig(bits=4))
        modifier.quantize(
            base,
            [LayerQuantSpec(layer_idx=0, weight_bits=4, kv_bits=4, method="bnb_nf4")],
            self.config.calib_data_dir,
            str(output_dir),
        )
        return str(output_dir)

    def resolve_agent_model(self, override: Optional[str]) -> str:
        if override:
            path = Path(override)
            if not path.exists():
                raise FileNotFoundError(f"Agent model not found: {override}")
            return str(path)

        registry = Path(self.config.registry_dir) / "default.json"
        if registry.exists():
            with open(registry, "r", encoding="utf-8") as f:
                records = json.load(f)
            for record in reversed(records):
                if record.get("status") == "stable" and record.get("model_path"):
                    path = Path(record["model_path"])
                    if path.exists():
                        logger.info(f"Using stable agent model: {path}")
                        return str(path)

        log_dir = Path(self.config.log_dir)
        candidates = sorted(
            log_dir.glob("finetune_default_v*/merged_quant_*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            logger.info(f"Using latest agent quant model: {candidates[0]}")
            return str(candidates[0])

        raise FileNotFoundError(
            "No agent quant model found. Run agent loop first or pass --agent-model."
        )

    def evaluate_model(
        self,
        label: str,
        model_path: str,
        eval_data_path: str,
        max_samples: int,
        run_ppl: bool,
        run_bench: bool,
        bench_rounds: int,
    ) -> ModelCompareMetrics:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"=== Evaluating [{label}] {model_path} ===")
        logger.info(
            f"[{label}] 逐条生成评测中 ({max_samples} 条), "
            "每条约 10-20s, 日志会每 10 条打印一次进度..."
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()
        device = next(model.parameters()).device

        datasets = self.config.eval.task_eval_datasets
        if datasets and datasets[0] == "simuhome":
            from .evaluator.simuhome_eval import evaluate_simuhome
            from .evaluator.task_eval import TaskEvalResult

            sh = evaluate_simuhome(
                model,
                tokenizer,
                device,
                self.config.eval.task_eval_data_dir,
                max_samples=max_samples,
            )
            task = TaskEvalResult(
                overall_score=sh.score,
                intent_accuracy=sh.action_match,
                device_accuracy=sh.goal_coverage,
                total_samples=sh.total_samples,
            )
        else:
            from .evaluator.task_eval import TaskEvaluator

            task = TaskEvaluator().evaluate(
                model,
                tokenizer,
                eval_data_path,
                device=str(device),
                max_samples=max_samples,
            )

        ppl = 0.0
        if run_ppl:
            logger.info(f"[{label}] 计算 PPL (wikitext2)...")
            ppl = self.eval_runner._eval_ppl(model, tokenizer, device)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        decode_tps = 0.0
        peak_mem = 0.0
        if run_bench:
            logger.info(f"[{label}] 运行推理速度 benchmark...")
            bench = self.bench.benchmark(
                model_path,
                num_tokens=64,
                warmup_rounds=1,
                bench_rounds=bench_rounds,
            )
            decode_tps = bench.decode_tok_per_s
            peak_mem = bench.peak_memory_gb

        return ModelCompareMetrics(
            label=label,
            model_path=model_path,
            task=task,
            ppl=ppl,
            decode_tok_per_s=decode_tps,
            peak_memory_gb=peak_mem,
        )


def _print_report(report: CompareReport) -> None:
    b, a = report.baseline, report.agent
    s = report.summary()

    def row(name: str, bval: float, aval: float, higher_better: bool = True) -> None:
        delta = aval - bval
        sign = "+" if delta >= 0 else ""
        winner = ""
        if abs(delta) > 1e-6:
            if higher_better:
                winner = "  ← Agent 更好" if delta > 0 else "  ← Baseline 更好"
            else:
                winner = "  ← Agent 更好" if delta < 0 else "  ← Baseline 更好"
        print(f"  {name:<22} {bval:>10.4f} {aval:>10.4f} {sign}{delta:>9.4f}{winner}")

    print("\n" + "=" * 72)
    print("  量化对比实验: 直接量化 (Baseline) vs Agent 量化")
    print("=" * 72)
    print(f"  评测集: {report.eval_data}")
    print(f"  样本数: {report.max_samples or '全部'}")
    print(f"  Baseline: {b.model_path}")
    print(f"  Agent:    {a.model_path}")
    print("-" * 72)
    print(f"  {'指标':<22} {'Baseline':>10} {'Agent':>10} {'Delta':>10}")
    print("-" * 72)
    row("overall_score", b.task.overall_score, a.task.overall_score)
    row("intent_accuracy", b.task.intent_accuracy, a.task.intent_accuracy)
    row("device_accuracy", b.task.device_accuracy, a.task.device_accuracy)
    row("slot_f1", b.task.slot_f1, a.task.slot_f1)
    row("response_quality", b.task.response_quality, a.task.response_quality)
    row("safety_score", b.task.safety_score, a.task.safety_score)
    row("PPL (wikitext2)", b.ppl, a.ppl, higher_better=False)
    row("decode tok/s", b.decode_tok_per_s, a.decode_tok_per_s)
    row("peak memory (GB)", b.peak_memory_gb, a.peak_memory_gb, higher_better=False)
    print("-" * 72)

    if s["agent_wins_overall"]:
        print("  结论: Agent 量化在任务综合分上优于直接量化 ✓")
    elif abs(s["overall_delta"]) < 0.01:
        print("  结论: 两者任务综合分接近，Agent 未显著拉开差距")
    else:
        print("  结论: 直接量化任务综合分更高，需检查微调/量化策略")
    print("=" * 72 + "\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="对比直接量化 vs Agent 量化在同一评测集上的表现"
    )
    parser.add_argument("--config", default="configs/nvidia_24g.yaml")
    parser.add_argument("--agent-model", default=None, help="Agent 量化模型路径 (默认取 stable)")
    parser.add_argument("--baseline-dir", default=None, help="直接量化输出目录 (默认 log_dir/compare_baseline/bnb_nf4)")
    parser.add_argument("--eval-data", default=None, help="评测 JSONL (默认 eval_data/smart_home_test.jsonl)")
    parser.add_argument("--max-samples", type=int, default=0, help="任务评测样本数, 0=全部")
    parser.add_argument("--force-baseline-quant", action="store_true", help="强制重新做直接量化")
    parser.add_argument("--no-ppl", action="store_true", help="跳过 PPL 评测")
    parser.add_argument("--no-bench", action="store_true", help="跳过速度/显存 benchmark")
    parser.add_argument("--bench-rounds", type=int, default=3)
    parser.add_argument("--output", default=None, help="JSON 报告输出路径")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    config = load_config(args.config)
    runner = BaselineCompareRunner(config)

    if args.eval_data:
        eval_data = args.eval_data
    elif config.eval.task_eval_datasets and config.eval.task_eval_datasets[0] == "simuhome":
        eval_data = config.eval.task_eval_data_dir
    else:
        eval_data = str(Path(config.eval.task_eval_data_dir) / "smart_home_test.jsonl")
    if not Path(eval_data).exists():
        raise FileNotFoundError(f"Eval data not found: {eval_data}")

    max_samples = args.max_samples if args.max_samples > 0 else 10_000

    baseline_dir = Path(
        args.baseline_dir or Path(config.log_dir) / "compare_baseline" / "bnb_nf4"
    )
    baseline_path = runner.resolve_baseline_model(
        baseline_dir, force_requant=args.force_baseline_quant
    )
    agent_path = runner.resolve_agent_model(args.agent_model)

    baseline = runner.evaluate_model(
        "Baseline (直接量化)",
        baseline_path,
        eval_data,
        max_samples=max_samples,
        run_ppl=not args.no_ppl,
        run_bench=not args.no_bench,
        bench_rounds=args.bench_rounds,
    )
    agent = runner.evaluate_model(
        "Agent (微调+量化)",
        agent_path,
        eval_data,
        max_samples=max_samples,
        run_ppl=not args.no_ppl,
        run_bench=not args.no_bench,
        bench_rounds=args.bench_rounds,
    )

    report = CompareReport(
        baseline=baseline,
        agent=agent,
        eval_data=eval_data,
        max_samples=args.max_samples,
    )

    _print_report(report)

    out = args.output or str(
        Path(config.log_dir)
        / f"compare_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
    logger.info(f"Report saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
