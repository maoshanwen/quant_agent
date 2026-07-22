#!/usr/bin/env python3
"""quant_task — unified evaluation runner for MatPlotAgent, ChinaTravel, SimuHome.

Usage:
    # Dry run (verify data loading, no LLM calls)
    python quant_task/run_eval.py --config quant_task/config.yaml --dry-run

    # Full evaluation (requires local LLM server, e.g. vLLM)
    python quant_task/run_eval.py --config quant_task/config.yaml

    # Single task
    python quant_task/run_eval.py --config quant_task/config.yaml --task matplot

    # SimuHome with live simulator
    cd quant_task/SimuHome && python -m uvicorn src.simulator.api.app:app --port 8080 &
    python quant_task/run_eval.py --config quant_task/config.yaml --task simuhome
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from edge_task.llm_client import LocalLLMClient, LocalModelClient
from edge_task.tasks.base import BaseTask, EvalResult
from edge_task.tasks.matplot_task import MatPlotTask
from edge_task.tasks.chinatravel_task import ChinaTravelTask
from edge_task.tasks.simuhome_task import SimuHomeTask

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("quant_task")

TASK_REGISTRY: dict[str, type[BaseTask]] = {
    "matplot": MatPlotTask,
    "chinatravel": ChinaTravelTask,
    "simuhome": SimuHomeTask,
}


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(data_path: str) -> str:
    if os.path.isabs(data_path):
        return data_path
    return str(PROJECT_ROOT / data_path)


def run_task(
    task: BaseTask,
    items: list[dict],
    llm_client: LocalLLMClient,
    task_cfg: dict,
    dry_run: bool = False,
) -> list[EvalResult]:
    results = []
    for i, item in enumerate(items):
        if dry_run:
            messages = task.build_prompt(item)
            task_id = item.get("id", item.get("uid", item.get("_query_id",
                        item.get("_source_file", i))))
            if messages:
                prompt_len = sum(len(m["content"]) for m in messages)
                first_80 = messages[-1]["content"][:80].replace("\n", " ")
            else:
                prompt_len = 0
                first_80 = "(prompt built at run time)"
            logger.info(
                "[dry-run] %s #%s — prompt ~%d chars, preview: %s",
                task.name, task_id, prompt_len, first_80,
            )
            continue

        try:
            extra_kwargs = {}
            if task.name == "matplot":
                extra_kwargs["workspace"] = resolve_path(
                    task_cfg.get("workspace", "eval/edge_task/results/matplot_workspace")
                )
            elif task.name == "simuhome":
                extra_kwargs["simulator_port"] = task_cfg.get("simulator_port", 8080)
                extra_kwargs["strategy"] = task_cfg.get("strategy", "react")
                extra_kwargs["max_steps"] = task_cfg.get("max_steps", 20)

            result = task.run_item(item, llm_client, **extra_kwargs)
            results.append(result)
            logger.info(
                "[%d/%d] %s #%s — %s",
                i + 1, len(items), task.name, result.task_id,
                {k: f"{v:.2f}" for k, v in result.scores.items()},
            )
        except Exception as e:
            logger.error("[%d/%d] %s error: %s", i + 1, len(items), task.name, e)

    return results


def aggregate_results(results: list[EvalResult]) -> dict[str, float]:
    if not results:
        return {}
    score_sums: dict[str, float] = defaultdict(float)
    for r in results:
        for k, v in r.scores.items():
            score_sums[k] += v
    return {k: v / len(results) for k, v in score_sums.items()}


def _group_by_difficulty(results: list[EvalResult]) -> dict[str, list[EvalResult]]:
    groups: dict[str, list[EvalResult]] = {}
    for r in results:
        level = r.metadata.get("difficulty", "all")
        groups.setdefault(level, []).append(r)
    return groups


def print_report(all_results: dict[str, list[EvalResult]]):
    print("\n" + "=" * 65)
    print("  quant_task Evaluation Report")
    print("=" * 65)

    for task_name, results in all_results.items():
        if not results:
            print(f"\n  {task_name}: no results (dry-run / disabled / error)")
            continue

        groups = _group_by_difficulty(results)
        has_levels = len(groups) > 1 or "all" not in groups

        agg = aggregate_results(results)
        print(f"\n  {task_name} ({len(results)} samples):")
        for k, v in agg.items():
            print(f"    {k:25s} {v:.1%}")

        if has_levels:
            for level in sorted(groups.keys()):
                level_results = groups[level]
                level_agg = aggregate_results(level_results)
                metrics = "  ".join(f"{k}={v:.0%}" for k, v in level_agg.items())
                print(f"      {level:6s} ({len(level_results):2d}):  {metrics}")

    all_scores = []
    for results in all_results.values():
        agg = aggregate_results(results)
        if agg:
            main_key = list(agg.keys())[0]
            all_scores.append(agg[main_key])
    if all_scores:
        print(f"\n  Overall (main metric avg): {sum(all_scores)/len(all_scores):.1%}")
    print("=" * 65 + "\n")


def save_results(all_results: dict[str, list[EvalResult]], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    for task_name, results in all_results.items():
        if not results:
            continue
        out_path = os.path.join(output_dir, f"{task_name}_results.json")
        data = [
            {
                "task_name": r.task_name,
                "task_id": r.task_id,
                "scores": r.scores,
                "metadata": r.metadata,
                "response": r.response,
            }
            for r in results
        ]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("Saved %d results to %s", len(data), out_path)

    summary = {}
    for task_name, results in all_results.items():
        summary[task_name] = {
            "num_samples": len(results),
            "scores": aggregate_results(results),
        }
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("Summary saved to %s", summary_path)


def main():
    parser = argparse.ArgumentParser(description="quant_task unified evaluator")
    parser.add_argument("--config", type=str, default="eval/edge_task/config.yaml")
    parser.add_argument("--task", type=str, default=None,
                        choices=list(TASK_REGISTRY.keys()),
                        help="Run only a specific task")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only load data and build prompts, don't call LLM")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Override model path (forces backend=local)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output_dir (also isolates matplot workspace); "
                             "use per-host distinct dirs for multi-machine parallel runs")
    args = parser.parse_args()

    config = load_config(args.config)

    llm_cfg = config.get("llm", {})
    backend = llm_cfg.get("backend", "api")

    if args.model_path:
        backend = "local"

    if backend == "local":
        model_path = args.model_path or llm_cfg.get("model_path", llm_cfg.get("model", ""))
        llm_client = LocalModelClient(
            model_path=model_path,
            temperature=llm_cfg.get("temperature", 0),
            max_tokens=llm_cfg.get("max_tokens", 4096),
            device=llm_cfg.get("device", "auto"),
        )
    else:
        llm_client = LocalLLMClient(
            api_base=llm_cfg.get("api_base", "http://localhost:8000/v1"),
            model=llm_cfg.get("model", "Qwen/Qwen2.5-7B-Instruct"),
            temperature=llm_cfg.get("temperature", 0),
            max_tokens=llm_cfg.get("max_tokens", 4096),
        )

    output_dir = resolve_path(args.output_dir) if args.output_dir else resolve_path(config.get("output_dir", "eval/edge_task/results"))
    if args.output_dir:
        _mp = config.get("tasks", {}).get("matplot")
        if isinstance(_mp, dict):
            _mp["workspace"] = os.path.join(output_dir, "matplot_workspace")
    all_results: dict[str, list[EvalResult]] = {}

    tasks_config = config.get("tasks", {})
    for task_name, task_cls in TASK_REGISTRY.items():
        if args.task and args.task != task_name:
            continue

        task_cfg = tasks_config.get(task_name, {})
        if not task_cfg.get("enabled", True):
            logger.info("Skipping disabled task: %s", task_name)
            continue

        logger.info("=" * 50)
        logger.info("Task: %s", task_name)
        logger.info("=" * 50)

        task = task_cls()

        data_path = resolve_path(task_cfg.get("data_path", ""))
        load_kwargs = {
            k: v for k, v in task_cfg.items()
            if k not in ("enabled", "data_path", "workspace", "model_type",
                         "simulator_port", "strategy", "max_steps", "agent")
        }
        items = task.load_data(data_path, **load_kwargs)

        if not items:
            logger.warning("No data loaded for %s, skipping", task_name)
            all_results[task_name] = []
            continue

        logger.info("Loaded %d items for %s", len(items), task_name)

        t0 = time.time()
        results = run_task(task, items, llm_client, task_cfg, dry_run=args.dry_run)
        elapsed = time.time() - t0

        all_results[task_name] = results
        logger.info("%s completed in %.1fs", task_name, elapsed)

    print_report(all_results)

    if not args.dry_run and any(all_results.values()):
        save_results(all_results, output_dir)


if __name__ == "__main__":
    main()
