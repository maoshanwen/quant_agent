#!/usr/bin/env python3
"""多 seed SimuHome 在线适配 — 统计显著性验证.

用 5 个 seed 跑同一实验，输出均值±标准差和 95% 置信区间.

输出:
    results/online_adapt_multiseed/multiseed_SimuHome.json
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

SEEDS = [42, 123, 456, 789, 1024]
TASK = "SimuHome"
STRATEGIES = ["learned", "fixed", "periodic", "random"]


def run_multiseed():
    os.makedirs("results/online_adapt_multiseed", exist_ok=True)

    all_seed_results = {}

    for seed in SEEDS:
        logger.info(f"\n{'='*60}\nSeed: {seed}\n{'='*60}")
        seed_data = {}

        for strategy in STRATEGIES:
            env = SimulatedTaskEnvironment(TASK, seed=seed)
            results = run_single_strategy(
                strategy_name=strategy,
                env=env,
                max_rounds=15,
                episodes_per_round=100,
                seed=seed,
            )
            seed_data[strategy] = results

        all_seed_results[seed] = seed_data

    # 计算统计量
    stats = {}
    for strategy in STRATEGIES:
        initial_scores = []
        final_scores = []
        improvements = []
        n_triggers_list = []
        # 每轮的 score 曲线 (用于绘制 mean ± std)
        per_round_scores = []

        for seed in SEEDS:
            data = all_seed_results[seed][strategy]
            initial_scores.append(data[0]["pre_score"])
            final_scores.append(data[-1]["post_score"])
            improvements.append(data[-1]["post_score"] - data[0]["pre_score"])
            n_triggers_list.append(sum(1 for r in data if r["triggered"]))
            per_round_scores.append([r["post_score"] for r in data])

        per_round_scores = np.array(per_round_scores)  # (n_seeds, n_rounds)

        stats[strategy] = {
            "initial_score": {
                "mean": float(np.mean(initial_scores)),
                "std": float(np.std(initial_scores, ddof=1)),
                "ci95": float(1.96 * np.std(initial_scores, ddof=1) / np.sqrt(len(SEEDS))),
            },
            "final_score": {
                "mean": float(np.mean(final_scores)),
                "std": float(np.std(final_scores, ddof=1)),
                "ci95": float(1.96 * np.std(final_scores, ddof=1) / np.sqrt(len(SEEDS))),
            },
            "improvement": {
                "mean": float(np.mean(improvements)),
                "std": float(np.std(improvements, ddof=1)),
                "ci95": float(1.96 * np.std(improvements, ddof=1) / np.sqrt(len(SEEDS))),
            },
            "n_triggers": {
                "mean": float(np.mean(n_triggers_list)),
                "std": float(np.std(n_triggers_list, ddof=1)),
            },
            "per_round_mean": per_round_scores.mean(axis=0).tolist(),
            "per_round_std": per_round_scores.std(axis=0, ddof=1).tolist(),
            "per_round_ci95": (1.96 * per_round_scores.std(axis=0, ddof=1) / np.sqrt(len(SEEDS))).tolist(),
        }

    output = {
        "task": TASK,
        "n_seeds": len(SEEDS),
        "seeds": SEEDS,
        "max_rounds": 15,
        "episodes_per_round": 100,
        "stats": stats,
        "raw_data": {
            str(seed): {
                s: [{"round": r["round"], "post_score": r["post_score"], "triggered": r["triggered"]} for r in data]
                for s, data in seed_data.items()
            }
            for seed, seed_data in all_seed_results.items()
        },
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path("results/online_adapt_multiseed") / f"multiseed_{TASK}_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=float)

    logger.info(f"\nMulti-seed results saved to {out_path}")

    # 打印汇总
    print("\n" + "=" * 70)
    print(f"Multi-Seed SimuHome Online Adaptation (n={len(SEEDS)} seeds)")
    print("=" * 70)
    print(f"{'Strategy':<12} {'Initial':>10} {'Final':>10} {'Δ':>10} {'Triggers':>10}")
    print("-" * 70)
    for strategy in STRATEGIES:
        s = stats[strategy]
        print(
            f"{strategy:<12} "
            f"{s['initial_score']['mean']:.3f}±{s['initial_score']['std']:.3f} "
            f"{s['final_score']['mean']:.3f}±{s['final_score']['std']:.3f} "
            f"{s['improvement']['mean']:+.3f}±{s['improvement']['std']:.3f} "
            f"{s['n_triggers']['mean']:.1f}±{s['n_triggers']['std']:.1f}"
        )

    return output


if __name__ == "__main__":
    run_multiseed()
