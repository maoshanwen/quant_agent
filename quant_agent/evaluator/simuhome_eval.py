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
    eval_dir = str(Path(_project_root()) / "eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)

    from edge_task.tasks.simuhome_task import SimuHomeTask
    from quant_agent.data.quant_task_train import (
        SIMUHOME_SYSTEM_PROMPT,
        _build_simuhome_user_msg,
        _build_simuhome_messages,
    )
    from edge_task.tasks import simuhome_task as sim_mod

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

    import re
    import torch

    model.eval()

    use_chat_template = bool(getattr(tokenizer, "chat_template", None))
    if use_chat_template:
        logger.info("SimuHome eval: using tokenizer.apply_chat_template")
    else:
        logger.info("SimuHome eval: tokenizer has no chat_template, falling back to raw prompt")

    def _build_prompt(episode: dict) -> tuple[str, str]:
        """Return (display_user_msg, tokenizer-ready prompt string)."""
        user_msg = _build_simuhome_user_msg(episode)
        if use_chat_template:
            messages = _build_simuhome_messages(episode, include_assistant=False)
            try:
                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,    # Qwen3: turn off reasoning
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
        else:
            prompt = f"{SIMUHOME_SYSTEM_PROMPT}\n\n{user_msg}\nAssistant:"
        return user_msg, prompt

    _THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

    def _strip_thinking(text: str) -> str:
        """Remove Qwen3-style <think>...</think> tags before parsing."""
        return _THINK_RE.sub("", text).strip()
    scores = []
    action_scores = []
    goal_scores = []
    sample_dumps: list[str] = []      # 前 3 条 + 失败前 3 条
    failed_dumps: list[str] = []
    PREVIEW_HEAD = 3
    PREVIEW_FAIL = 3
    DUMP_MAX_CHARS = 800

    def _truncate(s: str, n: int = DUMP_MAX_CHARS) -> str:
        s = s.replace("\n", "\\n")
        return s if len(s) <= n else s[:n] + f"...(+{len(s)-n} chars)"

    total = len(episodes)
    logger.info(f"SimuHome eval started: {total} episodes")
    for idx, episode in enumerate(episodes, start=1):
        user_msg, prompt = _build_prompt(episode)
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

        with torch.no_grad():
            output = model.generate(
                input_ids, max_new_tokens=256,
                do_sample=False, temperature=None, top_p=None, top_k=None,
            )
        raw_response = tokenizer.decode(
            output[0][input_ids.shape[1]:], skip_special_tokens=True
        )
        response = _strip_thinking(raw_response)

        predicted = sim_mod._parse_actions(response)
        expected = episode.get("eval", {}).get("required_actions", [])
        goals = episode.get("eval", {}).get("goals", [])
        action_score = sim_mod._match_actions(predicted, expected)
        goal_score = sim_mod._match_goals(predicted, goals)
        score = 1.0 if action_score == 1.0 and goal_score == 1.0 else 0.0

        scores.append(score)
        action_scores.append(action_score)
        goal_scores.append(goal_score)

        # 调试可视化: 前 3 条全留, 后面只留失败前 3 条
        if idx <= PREVIEW_HEAD or (
            score == 0.0 and len(failed_dumps) < PREVIEW_FAIL
        ):
            dump = (
                f"--- episode #{idx} (action={action_score:.2f} "
                f"goal={goal_score:.2f} score={score:.1f}) ---\n"
                f"  user_msg : {_truncate(user_msg, 300)}\n"
                f"  response : {_truncate(response)}\n"
                f"  parsed   : {_truncate(json.dumps(predicted, ensure_ascii=False))}\n"
                f"  expected : {_truncate(json.dumps(expected, ensure_ascii=False))}\n"
                f"  goals    : {_truncate(json.dumps(goals, ensure_ascii=False))}"
            )
            if idx <= PREVIEW_HEAD:
                sample_dumps.append(dump)
            else:
                failed_dumps.append(dump)

        if idx == 1 or idx % 10 == 0 or idx == total:
            logger.info(f"SimuHome eval progress: {idx}/{total}")

    # 打印样本 — 头部样本无论好坏都打, 失败样本帮你定位为啥 0 分
    for d in sample_dumps:
        for line in d.split("\n"):
            logger.info(line)
    if failed_dumps:
        logger.info("--- additional failed samples ---")
        for d in failed_dumps:
            for line in d.split("\n"):
                logger.info(line)

    # 解析失败率: 模型有输出但 _parse_actions 返回 [] 的比例
    empty_predicted = sum(1 for s in action_scores if s == 0.0)
    parse_fail_rate = empty_predicted / max(total, 1)

    result = SimuHomeEvalResult(
        score=sum(scores) / len(scores),
        action_match=sum(action_scores) / len(action_scores),
        goal_coverage=sum(goal_scores) / len(goal_scores),
        total_samples=total,
    )
    logger.info(
        "SimuHome eval: score=%.3f action_match=%.3f goal_coverage=%.3f "
        "parse_fail_rate=%.2f (%d episodes)",
        result.score,
        result.action_match,
        result.goal_coverage,
        parse_fail_rate,
        result.total_samples,
    )
    return result
