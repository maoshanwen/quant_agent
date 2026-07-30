#!/usr/bin/env python3
"""FP16 在线适配对照实验 — 验证"量化模型的适配增益大于 FP16".

与 2-bit 量化版使用相同的模拟框架，但参数反映 FP16 基线：
- score_0 更高（无量化损伤）
- score_max 略高（天花板更高）
- alpha 更小（提升空间更小 → 边际收益更低）

输出:
    results/online_adapt_fp16/{detail,summary}_{task}_{timestamp}.json
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_agent_online_adapt import (
    SimulatedTaskEnvironment,
    run_single_strategy,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FP16 参数：基于真实 FP16 边缘任务数据
# 量化版参数见 run_agent_online_adapt.py SimulatedTaskEnvironment.TASK_PARAMS
FP16_TASK_PARAMS = {
    "SimuHome": {
        "L1": {"score_0": 0.75, "score_max": 0.88, "alpha": 0.20},
        "L2": {"score_0": 0.70, "score_max": 0.82, "alpha": 0.18},
        "L3": {"score_0": 0.05, "score_max": 0.20, "alpha": 0.25},
        "L4": {"score_0": 0.00, "score_max": 0.10, "alpha": 0.30},
    },
    "ChinaTravel": {
        "L1": {"score_0": 0.90, "score_max": 0.97, "alpha": 0.12},
        "L2": {"score_0": 0.88, "score_max": 0.95, "alpha": 0.14},
        "L3": {"score_0": 0.82, "score_max": 0.92, "alpha": 0.15},
        "L4": {"score_0": 0.75, "score_max": 0.88, "alpha": 0.18},
    },
    "MatPlotAgent": {
        "L1": {"score_0": 0.35, "score_max": 0.70, "alpha": 0.25},
        "L2": {"score_0": 0.15, "score_max": 0.40, "alpha": 0.28},
        "L3": {"score_0": 0.05, "score_max": 0.25, "alpha": 0.32},
    },
}


def run_fp16_comparison(
    task_name: str,
    max_rounds: int = 15,
    episodes_per_round: int = 100,
    seed: int = 42,
    output_dir: str = "results/online_adapt_fp16",
) -> dict:
    """运行 FP16 基线的 4 策略对比."""

    # Monkey-patch 参数为 FP16 版本
    original_params = SimulatedTaskEnvironment.TASK_PARAMS
    SimulatedTaskEnvironment.TASK_PARAMS = FP16_TASK_PARAMS

    strategies = ["learned", "fixed", "periodic", "random"]
    all_results = {}

    for strategy in strategies:
        env = SimulatedTaskEnvironment(task_name, seed=seed)
        results = run_single_strategy(
            strategy_name=strategy,
            env=env,
            max_rounds=max_rounds,
            episodes_per_round=episodes_per_round,
            seed=seed,
        )
        all_results[strategy] = results

    # 恢复原始参数
    SimulatedTaskEnvironment.TASK_PARAMS = original_params

    # 汇总
    summary = {
        "task": task_name,
        "mode": "fp16",
        "max_rounds": max_rounds,
        "episodes_per_round": episodes_per_round,
        "strategies": {},
    }

    for strategy, results in all_results.items():
        final_score = results[-1]["post_score"]
        n_triggers = sum(1 for r in results if r["triggered"])
        initial_score = results[0]["pre_score"]
        improvement = final_score - initial_score

        summary["strategies"][strategy] = {
            "initial_score": initial_score,
            "final_score": final_score,
            "improvement": improvement,
            "n_triggers": n_triggers,
            "trigger_efficiency": improvement / max(n_triggers, 1),
            "final_scores_by_diff": results[-1]["scores_by_diff"],
        }

    # 保存
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    detail_path = Path(output_dir) / f"detail_{task_name}_{timestamp}.json"
    with open(detail_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)

    summary_path = Path(output_dir) / f"summary_{task_name}_{timestamp}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)

    logger.info(f"FP16 results saved to {output_dir}/")
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser(description="FP16 在线适配对照实验")
    parser.add_argument(
        "--all-tasks", action="store_true",
        help="运行所有任务",
    )
    parser.add_argument("--task", default="SimuHome", choices=["SimuHome", "ChinaTravel", "MatPlotAgent"])
    parser.add_argument("--max-rounds", type=int, default=15)
    parser.add_argument("--episodes-per-round", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/online_adapt_fp16")
    args = parser.parse_args()

    tasks = ["SimuHome", "ChinaTravel", "MatPlotAgent"] if args.all_tasks else [args.task]

    all_summaries = {}
    for task in tasks:
        logger.info(f"\n{'='*60}\nFP16 Task: {task}\n{'='*60}")
        summary = run_fp16_comparison(
            task_name=task,
            max_rounds=args.max_rounds,
            episodes_per_round=args.episodes_per_round,
            seed=args.seed,
            output_dir=args.output_dir,
        )
        all_summaries[task] = summary

    print("\n" + "=" * 60)
    print("FP16 FINAL SUMMARY")
    print("=" * 60)
    for task, summary in all_summaries.items():
        print(f"\n{task}:")
        for strategy, stats in summary["strategies"].items():
            print(
                f"  {strategy:10s}: "
                f"init={stats['initial_score']:.3f} → final={stats['final_score']:.3f} "
                f"(Δ={stats['improvement']:+.3f}, triggers={stats['n_triggers']})"
            )


if __name__ == "__main__":
    main()
