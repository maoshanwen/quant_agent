#!/usr/bin/env python3
"""Lightweight edge-only evaluator — loads a model and runs MatPlot + ChinaTravel.

Skips PPL, general bench, and hardware bench for speed.

Usage:
    python scripts/run_edge_only.py --model /path/to/model --bits 4
    python scripts/run_edge_only.py --model /path/to/model --task matplot
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("edge_only")

EDGE_ROOT = PROJECT_ROOT / "eval" / "edge_task"

DEFAULT_MATPLOT_DATA = str(EDGE_ROOT / "MatPlotAgent" / "benchmark_data")
DEFAULT_CHINATRAVEL_DATA = str(EDGE_ROOT / "eval_stratified" / "chinatravel")


def run_matplot(model_path: str, data_dir: str, max_samples: int) -> dict:
    from edge_task.tasks.matplot_task import MatPlotTask
    from edge_task.llm_client import LocalModelClient

    client = LocalModelClient(model_path=model_path, max_tokens=4096)
    task = MatPlotTask()

    num_samples = max_samples if max_samples > 0 else 0  # 0 = all
    items = task.load_data(data_dir, num_samples=num_samples)
    logger.info("MatPlot: loaded %d items from %s", len(items), data_dir)

    if not items:
        return {"error": "no data loaded", "total_samples": 0}

    scores_list = []
    t0 = time.time()
    for i, item in enumerate(items):
        try:
            result = task.run_item(item, client, workspace="")
            s = result.scores
            scores_list.append(s)
        except Exception as e:
            logger.error("MatPlot #%d error: %s", i, e)
            scores_list.append({})
        if (i + 1) % 5 == 0 or i == len(items) - 1:
            done = i + 1
            exec_rate = sum(s.get("exec_success", 0) for s in scores_list) / done
            logger.info("MatPlot progress: %d/%d, exec=%.2f", done, len(items), exec_rate)

    elapsed = time.time() - t0
    avg = lambda key: sum(s.get(key, 0) for s in scores_list) / len(scores_list) if scores_list else 0.0

    return {
        "total_samples": len(scores_list),
        "exec_success": round(avg("exec_success"), 4),
        "plot_generated": round(avg("plot_generated"), 4),
        "has_data": round(avg("has_data"), 4),
        "has_title": round(avg("has_title"), 4),
        "has_xlabel": round(avg("has_xlabel"), 4),
        "has_ylabel": round(avg("has_ylabel"), 4),
        "has_legend": round(avg("has_legend"), 4),
        "plot_completeness": round(avg("plot_completeness"), 4),
        "elapsed_seconds": round(elapsed, 1),
    }


def run_chinatravel(model_path: str, data_dir: str, max_samples: int) -> dict:
    from edge_task.tasks.chinatravel_task import ChinaTravelTask
    from edge_task.llm_client import LocalModelClient

    client = LocalModelClient(model_path=model_path, max_tokens=4096)
    task = ChinaTravelTask()

    num_samples = max_samples if max_samples > 0 else 0
    items = task.load_data(data_dir, num_samples=num_samples)
    logger.info("ChinaTravel: loaded %d items from %s", len(items), data_dir)

    if not items:
        return {"error": "no data loaded", "total_samples": 0}

    all_scores = []
    t0 = time.time()
    for i, item in enumerate(items):
        try:
            result = task.run_item(item, client)
            all_scores.append(result.scores)
        except Exception as e:
            logger.error("ChinaTravel #%d error: %s", i, e)
            all_scores.append({})
        if (i + 1) % 5 == 0 or i == len(items) - 1:
            done = i + 1
            schema_rate = sum(s.get("schema_full_pass", 0) for s in all_scores) / done
            logger.info("ChinaTravel progress: %d/%d, schema=%.2f", done, len(items), schema_rate)

    elapsed = time.time() - t0
    avg = lambda key: sum(s.get(key, 0) for s in all_scores) / len(all_scores) if all_scores else 0.0

    return {
        "total_samples": len(all_scores),
        "parseable": round(avg("parseable"), 4),
        "schema_full_pass": round(avg("schema_full_pass"), 4),
        "commonsense_pass": round(avg("commonsense_pass"), 4),
        "all_pass": round(avg("all_pass"), 4),
        "elapsed_seconds": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Edge-only evaluation (MatPlot + ChinaTravel)")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--task", type=str, default=None, choices=["matplot", "chinatravel"],
                        help="Run only a specific task (default: both)")
    parser.add_argument("--matplot-data", type=str, default=DEFAULT_MATPLOT_DATA)
    parser.add_argument("--chinatravel-data", type=str, default=DEFAULT_CHINATRAVEL_DATA)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Max samples per task (0=all)")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--bits", type=str, default="", help="Bit width label for output")
    args = parser.parse_args()

    results = {}
    run_matplot = args.task is None or args.task == "matplot"
    run_chinatravel = args.task is None or args.task == "chinatravel"

    if run_matplot:
        logger.info("=" * 60)
        logger.info("MatPlot Edge Task")
        logger.info("=" * 60)
        results["matplot"] = run_matplot(args.model, args.matplot_data, args.max_samples)

    if run_chinatravel:
        logger.info("=" * 60)
        logger.info("ChinaTravel Edge Task")
        logger.info("=" * 60)
        results["chinatravel"] = run_chinatravel(args.model, args.chinatravel_data, args.max_samples)

    # Summary
    print("\n" + "=" * 60)
    print("  EDGE TASK RESULTS")
    print("=" * 60)
    for name, res in results.items():
        if "error" in res:
            print(f"  {name}: ERROR — {res['error']}")
            continue
        print(f"  {name} ({res.get('total_samples', 0)} samples):")
        for k, v in res.items():
            if k != "total_samples" and k != "elapsed_seconds":
                print(f"    {k:25s} {v}")
        print(f"    {'elapsed':25s} {res.get('elapsed_seconds', 0):.1f}s")
    print("=" * 60)

    # Save
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        output_data = {
            "model": args.model,
            "bits": args.bits,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **results,
        }
        with open(out_path, "w") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        logger.info("Results saved to %s", out_path)
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
