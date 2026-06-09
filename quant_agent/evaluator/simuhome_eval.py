"""SimuHome 任务评测 — 与 quant_task 离线模式对齐."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class SimuHomeEvalResult:
    score: float = 0.0
    action_match: float = 0.0
    goal_coverage: float = 0.0
    total_samples: int = 0


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def evaluate_simuhome(
    model,
    tokenizer,
    device,
    data_path: str,
    max_samples: int = 500,
) -> SimuHomeEvalResult:
    """在 SimuHome JSON episodes 上评测 action/goal 匹配率."""
    root = str(_project_root())
    if root not in sys.path:
        sys.path.insert(0, root)

    from quant_task.tasks.simuhome_task import SimuHomeTask
    from quant_agent.data.quant_task_train import (
        SIMUHOME_SYSTEM_PROMPT,
        _build_simuhome_user_msg,
    )
    from quant_task.tasks import simuhome_task as sim_mod

    task = SimuHomeTask()
    episodes = task.load_data(
        data_path=data_path,
        num_samples=max_samples,
        query_types=["qt1", "qt2", "qt3"],
        cases=["feasible", "infeasible"],
        difficulty="all",
    )
    if not episodes:
        logger.warning(f"No SimuHome episodes found under {data_path}")
        return SimuHomeEvalResult()

    import torch

    model.eval()
    scores = []
    action_scores = []
    goal_scores = []

    total = len(episodes)
    logger.info(f"SimuHome eval started: {total} episodes")
    for idx, episode in enumerate(episodes, start=1):
        user_msg = _build_simuhome_user_msg(episode)
        prompt = f"{SIMUHOME_SYSTEM_PROMPT}\n\n{user_msg}\nAssistant:"
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=256, do_sample=False)
        response = tokenizer.decode(
            output[0][input_ids.shape[1]:], skip_special_tokens=True
        )

        predicted = sim_mod._parse_actions(response)
        expected = episode.get("eval", {}).get("required_actions", [])
        goals = episode.get("eval", {}).get("goals", [])
        action_score = sim_mod._match_actions(predicted, expected)
        goal_score = sim_mod._match_goals(predicted, goals)
        score = 1.0 if action_score == 1.0 and goal_score == 1.0 else 0.0

        scores.append(score)
        action_scores.append(action_score)
        goal_scores.append(goal_score)

        if idx == 1 or idx % 10 == 0 or idx == total:
            logger.info(f"SimuHome eval progress: {idx}/{total}")

    result = SimuHomeEvalResult(
        score=sum(scores) / len(scores),
        action_match=sum(action_scores) / len(action_scores),
        goal_coverage=sum(goal_scores) / len(goal_scores),
        total_samples=total,
    )
    logger.info(
        "SimuHome eval: score=%.3f action_match=%.3f goal_coverage=%.3f (%d episodes)",
        result.score,
        result.action_match,
        result.goal_coverage,
        result.total_samples,
    )
    return result
