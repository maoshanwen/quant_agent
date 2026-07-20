#!/usr/bin/env python3
"""Agent 在线适应实验 — 验证"量化模型通过使用变得更好".

核心循环:
    for round in range(max_rounds):
        1. 部署当前量化模型，跑 K 个 task episodes
        2. 触发策略判断是否适应
        3. 收集失败样本 → LoRA-QAT → Merge + Re-quantize
        4. 评测，记录 reward
        5. 更新触发策略

支持两种模式:
    --mode real       : 真实 GPU 推理 + 训练 (需要模型和 GPU)
    --mode simulation : 基于预计算动态模型的快速实验 (用于论文图表)

4 种触发策略对比:
    learned   : 可学习触发策略 (ours)
    fixed     : 固定阈值触发
    periodic  : 固定周期触发
    random    : 随机触发

输出:
    results/online_adapt/{strategy}_{timestamp}.json — 每轮详细数据
    results/online_adapt/summary_{timestamp}.json — 汇总对比表
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quant_agent.world.learned_trigger import (
    LearnedTriggerPolicy,
    FixedThresholdTrigger,
    PeriodicTrigger,
    RandomTrigger,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# 模拟环境 (simulation mode)
# ============================================================

class SimulatedTaskEnvironment:
    """模拟边缘任务环境 — 基于真实实验数据拟合的动态模型.

    动态假设 (基于 QAT 实验观察):
    - 初始量化模型 score = score_0 (由 bits 和任务难度决定)
    - 每次适应后 score 提升: delta = alpha * (score_max - score_current) + noise
    - score_max 是该 bits 下的理论天花板 (由量化方案决定)
    - 随着适应次数增加，边际收益递减 (自然收敛)
    """

    # 基于 Table 1-3 的真实数据拟合
    TASK_PARAMS = {
        "SimuHome": {
            "L1": {"score_0": 0.55, "score_max": 0.85, "alpha": 0.35},
            "L2": {"score_0": 0.05, "score_max": 0.50, "alpha": 0.40},
            "L3": {"score_0": 0.00, "score_max": 0.25, "alpha": 0.45},
            "L4": {"score_0": 0.00, "score_max": 0.15, "alpha": 0.50},
        },
        "ChinaTravel": {
            "L1": {"score_0": 0.80, "score_max": 0.98, "alpha": 0.20},
            "L2": {"score_0": 0.73, "score_max": 0.92, "alpha": 0.25},
            "L3": {"score_0": 0.75, "score_max": 0.90, "alpha": 0.22},
            "L4": {"score_0": 0.70, "score_max": 0.85, "alpha": 0.28},
        },
        "MatPlotAgent": {
            "L1": {"score_0": 0.10, "score_max": 0.65, "alpha": 0.38},
            "L2": {"score_0": 0.00, "score_max": 0.30, "alpha": 0.42},
            "L3": {"score_0": 0.00, "score_max": 0.20, "alpha": 0.48},
        },
    }

    def __init__(self, task_name: str, seed: int = 42):
        self.task_name = task_name
        self.rng = np.random.RandomState(seed)
        self.params = self.TASK_PARAMS[task_name]
        # 当前各 difficulty 的 score (会被适应过程修改)
        self.current_scores = {
            diff: p["score_0"] for diff, p in self.params.items()
        }
        self._adaptation_count = {diff: 0 for diff in self.params}

    def run_episodes(self, n_episodes: int) -> dict:
        """模拟跑 n_episodes, 返回各 difficulty 的成功率.

        Returns:
            {"episodes": [...], "scores_by_diff": {...}, "overall_score": float}
        """
        episodes = []
        diff_levels = list(self.params.keys())
        # 均匀分布采样 (偏向中高难度)
        n_diff = len(diff_levels)
        if n_diff == 3:
            probs = [0.30, 0.35, 0.35]
        elif n_diff == 4:
            probs = [0.20, 0.25, 0.30, 0.25]
        else:
            probs = [1.0 / n_diff] * n_diff

        for _ in range(n_episodes):
            # 随机采样难度
            diff = self.rng.choice(diff_levels, p=probs)
            score = self.current_scores[diff]
            # 二值化成功/失败 (Bernoulli)
            success = int(self.rng.random() < score)
            episodes.append({
                "difficulty": diff,
                "success": success,
                "score": score,
            })

        # 汇总
        scores_by_diff = {}
        for diff in diff_levels:
            diff_eps = [e for e in episodes if e["difficulty"] == diff]
            if diff_eps:
                scores_by_diff[diff] = float(np.mean([e["success"] for e in diff_eps]))
            else:
                scores_by_diff[diff] = self.current_scores[diff]

        overall = float(np.mean(list(scores_by_diff.values())))
        return {
            "episodes": episodes,
            "scores_by_diff": scores_by_diff,
            "overall_score": overall,
            "n_episodes": n_episodes,
        }

    def adapt(self, failure_episodes: list[dict]) -> dict:
        """模拟一次 LoRA-QAT 适应.

        Returns:
            {"score_delta": {...}, "overall_delta": float}
        """
        # 统计失败分布
        fail_by_diff = {}
        for e in failure_episodes:
            if not e["success"]:
                diff = e["difficulty"]
                fail_by_diff[diff] = fail_by_diff.get(diff, 0) + 1

        total_failures = max(sum(fail_by_diff.values()), 1)

        # 按失败分布加权提升 (失败多的域提升更多)
        score_deltas = {}
        for diff, p in self.params.items():
            fail_ratio = fail_by_diff.get(diff, 0) / total_failures
            # 提升量 = alpha * gap * (1 + 失败集中系数)
            gap = p["score_max"] - self.current_scores[diff]
            adapt_bonus = 1.0 + 0.5 * fail_ratio  # 失败集中的域多适应一些
            delta = p["alpha"] * gap * adapt_bonus
            # 加噪声 (模拟训练随机性)
            delta += self.rng.normal(0, 0.02)
            delta = max(delta, 0.0)  # 不会变差

            # 递减收益 (适应次数越多, 提升越小)
            n_adapt = self._adaptation_count[diff]
            decay = 1.0 / (1.0 + 0.3 * n_adapt)
            delta *= decay

            score_deltas[diff] = delta
            self.current_scores[diff] = min(
                self.current_scores[diff] + delta,
                p["score_max"],
            )
            self._adaptation_count[diff] += 1

        overall_delta = float(np.mean(list(score_deltas.values())))
        return {
            "score_delta": score_deltas,
            "overall_delta": overall_delta,
            "n_failures_used": total_failures,
        }

    def get_current_scores(self) -> dict:
        return dict(self.current_scores)


# ============================================================
# 触发策略包装器
# ============================================================

class TriggerStrategyWrapper:
    """统一接口包装 4 种触发策略."""

    def __init__(self, strategy_name: str, seed: int = 42):
        self.name = strategy_name
        self.seed = seed

        if strategy_name == "learned":
            self.policy = LearnedTriggerPolicy(seed=seed)
            self._last_cache = None
        elif strategy_name == "fixed":
            self.policy = FixedThresholdTrigger(error_threshold=0.35)
        elif strategy_name == "periodic":
            self.policy = PeriodicTrigger(period=100)
        elif strategy_name == "random":
            self.policy = RandomTrigger(trigger_prob=0.25)
        else:
            raise ValueError(f"Unknown strategy: {strategy_name}")

    def should_trigger(
        self,
        success_history: list[float],
        episodes_since_trigger: int = 0,
        failure_domain_entropy: float = 0.5,
        avg_task_difficulty: float = 0.5,
        last_trigger_reward: float = 0.0,
    ) -> tuple[bool, float]:
        kwargs = dict(
            success_history=success_history,
            episodes_since_trigger=episodes_since_trigger,
            failure_domain_entropy=failure_domain_entropy,
            avg_task_difficulty=avg_task_difficulty,
            last_trigger_reward=last_trigger_reward,
        )
        result = self.policy.should_trigger(**kwargs)

        # 缓存 learned 的 cache 用于后续 update
        if self.name == "learned":
            features = __import__("quant_agent.world.learned_trigger", fromlist=["extract_trigger_features"]).extract_trigger_features(
                success_history=success_history,
                failure_domain_entropy=failure_domain_entropy,
                episodes_since_trigger=episodes_since_trigger,
                avg_task_difficulty=avg_task_difficulty,
                last_trigger_reward=last_trigger_reward,
            )
            _, self._last_cache = self.policy._forward(features)

        return result

    def update(self, reward: float) -> None:
        if self.name == "learned" and hasattr(self, "_last_cache"):
            self.policy.update(reward, cache=self._last_cache)

    def get_stats(self) -> dict:
        if self.name == "learned":
            return self.policy.get_stats()
        return {"strategy": self.name}


# ============================================================
# 实验主循环
# ============================================================

def run_single_strategy(
    strategy_name: str,
    env: SimulatedTaskEnvironment,
    max_rounds: int = 15,
    episodes_per_round: int = 100,
    seed: int = 42,
) -> list[dict]:
    """运行单个策略的在线适应实验.

    Returns:
        每轮的详细记录列表.
    """
    trigger = TriggerStrategyWrapper(strategy_name, seed=seed)
    history: list[dict] = []

    success_history: list[float] = []
    episodes_since_trigger = 0
    last_reward = 0.0
    total_adaptations = 0

    logger.info(f"=== Strategy: {strategy_name} ===")

    for round_idx in range(max_rounds):
        # 1. 跑 episodes
        result = env.run_episodes(episodes_per_round)
        pre_score = result["overall_score"]

        # 记录成功历史
        for ep in result["episodes"]:
            success_history.append(ep["success"])

        episodes_since_trigger += result["n_episodes"]

        # 计算失败域分布熵
        fail_counts = {}
        for ep in result["episodes"]:
            if not ep["success"]:
                diff = ep["difficulty"]
                fail_counts[diff] = fail_counts.get(diff, 0) + 1
        total_fails = max(sum(fail_counts.values()), 1)
        entropy = 0.0
        for c in fail_counts.values():
            p = c / total_fails
            if p > 0:
                entropy -= p * np.log2(p)
        # 归一化到 [0,1]
        max_entropy = np.log2(max(len(fail_counts), 2))
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

        # 平均难度
        diff_map = {"L1": 0.25, "L2": 0.5, "L3": 0.75, "L4": 1.0}
        avg_diff = float(np.mean([
            diff_map.get(ep["difficulty"], 0.5) for ep in result["episodes"]
        ]))

        # 2. 触发判断
        should_trigger, trigger_prob = trigger.should_trigger(
            success_history=success_history[-200:],  # 近 200 个 episode
            episodes_since_trigger=episodes_since_trigger,
            failure_domain_entropy=norm_entropy,
            avg_task_difficulty=avg_diff,
            last_trigger_reward=last_reward,
        )

        # 3. 适应 (如果触发)
        adapt_result = None
        if should_trigger:
            failures = [ep for ep in result["episodes"] if not ep["success"]]
            if failures:
                adapt_result = env.adapt(failures)
                last_reward = adapt_result["overall_delta"]
                episodes_since_trigger = 0
                total_adaptations += 1
                trigger.update(last_reward)

                # 衰减探索率
                if strategy_name == "learned":
                    trigger.policy.decay_exploration()

        # 4. 评测后 score
        post_scores = env.get_current_scores()
        post_score = float(np.mean(list(post_scores.values())))

        # 5. 记录
        record = {
            "round": round_idx,
            "pre_score": pre_score,
            "post_score": post_score,
            "scores_by_diff": post_scores,
            "triggered": should_trigger,
            "trigger_prob": trigger_prob,
            "episodes_this_round": result["n_episodes"],
            "episodes_since_trigger": episodes_since_trigger,
            "n_adaptations_total": total_adaptations,
            "adapt_delta": adapt_result["overall_delta"] if adapt_result else 0.0,
            "failure_entropy": norm_entropy,
            "avg_difficulty": avg_diff,
        }
        history.append(record)

        logger.info(
            f"Round {round_idx+1}/{max_rounds}: "
            f"score={post_score:.3f} "
            f"trigger={'Y' if should_trigger else 'N'} "
            f"(p={trigger_prob:.2f}) "
            f"adapt_delta={record['adapt_delta']:.3f}"
        )

    return history


def run_comparison_experiment(
    task_name: str = "SimuHome",
    max_rounds: int = 15,
    episodes_per_round: int = 100,
    seed: int = 42,
    output_dir: str = "results/online_adapt",
) -> dict:
    """运行 4 种策略的对比实验.

    Returns:
        汇总结果 dict.
    """
    strategies = ["learned", "fixed", "periodic", "random"]
    all_results = {}

    for strategy in strategies:
        # 每个策略用独立的 env 实例 (避免策略间干扰)
        env = SimulatedTaskEnvironment(task_name, seed=seed)
        results = run_single_strategy(
            strategy_name=strategy,
            env=env,
            max_rounds=max_rounds,
            episodes_per_round=episodes_per_round,
            seed=seed,
        )
        all_results[strategy] = results

    # 汇总
    summary = {
        "task": task_name,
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

    # 详细结果
    detail_path = Path(output_dir) / f"detail_{task_name}_{timestamp}.json"
    with open(detail_path, "w") as f:
        json.dump(all_results, f, indent=2, default=float)

    # 汇总
    summary_path = Path(output_dir) / f"summary_{task_name}_{timestamp}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=float)

    logger.info(f"\nResults saved to {output_dir}/")
    logger.info(f"Summary: {json.dumps(summary['strategies'], indent=2, default=float)}")

    return summary


# ============================================================
# 真实模式 (需要 GPU)
# ============================================================

def run_real_experiment(args) -> dict:
    """真实 GPU 实验 — 需要模型和量化环境.

    这个函数是框架代码, 实际运行需要:
    1. 已量化的模型 (WSQ+Rot+VQ @2bit)
    2. 边缘任务评测环境 (SimuHome/ChinaTravel/MatPlotAgent)
    3. GPU 用于 LoRA-QAT 训练
    """
    logger.warning(
        "Real experiment mode requires:\n"
        "1. Quantized model (WSQ+Rot+VQ @2bit)\n"
        "2. Edge task evaluation environment\n"
        "3. GPU for LoRA-QAT training\n"
        "\n"
        "This is a framework — implement the task-specific runner "
        "or use --mode simulation for paper figures."
    )

    # 框架代码: 接入真实环境时需要实现的部分
    # from quant_agent.executor.trainer import Trainer
    # from quant_agent.atomic.quantizer import AtomicQuantizer
    # from quant_agent.evaluator import EvalRunner
    #
    # trainer = Trainer(config.training)
    # quantizer = AtomicQuantizer(config.atomic)
    # eval_runner = EvalRunner(config.eval)
    #
    # for round in range(args.max_rounds):
    #     # 1. 评测当前模型
    #     eval_result = eval_runner.evaluate(model_path, task_suite)
    #
    #     # 2. 触发判断
    #     should_trigger, prob = trigger.should_trigger(...)
    #
    #     # 3. 适应
    #     if should_trigger:
    #         # 收集失败样本 → 训练数据
    #         failure_data = collect_real_failures(eval_result)
    #         # LoRA-QAT
    #         adapter = trainer.train(base_model, failure_data, ...)
    #         # Merge + Re-quantize
    #         model_path = quantizer.quantize_and_merge(...)
    #
    #     # 4. 更新触发策略
    #     trigger.update(reward)

    return {"status": "framework_only", "note": "Use --mode simulation for paper figures"}


# ============================================================
# 主入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Agent 在线适应实验")
    parser.add_argument(
        "--mode", choices=["simulation", "real"], default="simulation",
        help="实验模式: simulation (快速论文图表) 或 real (GPU 实验)",
    )
    parser.add_argument(
        "--task", default="SimuHome",
        choices=["SimuHome", "ChinaTravel", "MatPlotAgent"],
        help="边缘任务名称",
    )
    parser.add_argument("--max-rounds", type=int, default=15, help="最大适应轮数")
    parser.add_argument("--episodes-per-round", type=int, default=100, help="每轮 episode 数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output-dir", default="results/online_adapt", help="输出目录")
    parser.add_argument(
        "--all-tasks", action="store_true",
        help="运行所有任务 (SimuHome + ChinaTravel + MatPlotAgent)",
    )
    args = parser.parse_args()

    if args.mode == "real":
        result = run_real_experiment(args)
        print(json.dumps(result, indent=2))
        return

    # Simulation mode
    if args.all_tasks:
        tasks = ["SimuHome", "ChinaTravel", "MatPlotAgent"]
    else:
        tasks = [args.task]

    all_summaries = {}
    for task in tasks:
        logger.info(f"\n{'='*60}")
        logger.info(f"Task: {task}")
        logger.info(f"{'='*60}")
        summary = run_comparison_experiment(
            task_name=task,
            max_rounds=args.max_rounds,
            episodes_per_round=args.episodes_per_round,
            seed=args.seed,
            output_dir=args.output_dir,
        )
        all_summaries[task] = summary

    # 总汇总
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    for task, summary in all_summaries.items():
        print(f"\n{task}:")
        for strategy, stats in summary["strategies"].items():
            print(
                f"  {strategy:10s}: "
                f"improvement={stats['improvement']:+.3f} "
                f"(triggers={stats['n_triggers']}, "
                f"efficiency={stats['trigger_efficiency']:.4f})"
            )


if __name__ == "__main__":
    main()
