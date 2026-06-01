"""有限状态机 — 驱动 Agent 主循环.

核心流程:
Idle → Collecting → Finetuning → Planning → Quantizing → Evaluating
→ BenchMarking → Canary → Stable → Idle
                → Attributing → Planning (retry)
          Canary → RollingBack → Idle

Finetuning 是"越用越好用"的关键:
  积累的任务数据 → QLoRA/蒸馏/QAT → 模型在目标任务上提升
  然后再量化这个"已经变强的模型"
"""

from __future__ import annotations

import logging
from enum import Enum

logger = logging.getLogger(__name__)


class State(Enum):
    IDLE = "idle"
    COLLECTING = "collecting"
    FINETUNING = "finetuning"
    PLANNING = "planning"
    QUANTIZING = "quantizing"
    EVALUATING = "evaluating"
    BENCHMARKING = "benchmarking"
    ATTRIBUTING = "attributing"
    CANARY = "canary"
    ROLLING_BACK = "rolling_back"
    STABLE = "stable"


TRANSITIONS: dict[State, dict[str, State]] = {
    State.IDLE: {
        "trigger": State.COLLECTING,
    },
    State.COLLECTING: {
        "calib_ready": State.FINETUNING,
    },
    State.FINETUNING: {
        "finetune_done": State.PLANNING,
        "skip_finetune": State.PLANNING,
    },
    State.PLANNING: {
        "plan_ok": State.QUANTIZING,
    },
    State.QUANTIZING: {
        "artifact_built": State.EVALUATING,
    },
    State.EVALUATING: {
        "floor_pass": State.BENCHMARKING,
        "floor_fail": State.ATTRIBUTING,
    },
    State.BENCHMARKING: {
        "gain_ok": State.CANARY,
        "gain_fail": State.ATTRIBUTING,
    },
    State.ATTRIBUTING: {
        "relax_retry": State.PLANNING,
        "give_up": State.IDLE,
    },
    State.CANARY: {
        "ok": State.STABLE,
        "fail": State.ROLLING_BACK,
    },
    State.ROLLING_BACK: {
        "done": State.IDLE,
    },
    State.STABLE: {
        "done": State.IDLE,
    },
}


class FSM:
    """Agent 状态机."""

    def __init__(self) -> None:
        self.state = State.IDLE
        self._retry_count = 0
        self._max_retries = 3

    def can_transition(self, event: str) -> bool:
        return event in TRANSITIONS.get(self.state, {})

    def transition(self, event: str) -> State:
        allowed = TRANSITIONS.get(self.state, {})
        if event not in allowed:
            raise ValueError(
                f"Invalid transition: {self.state.value} --{event}--> ? "
                f"(allowed events: {list(allowed.keys())})"
            )
        old = self.state
        self.state = allowed[event]
        if self.state == State.ATTRIBUTING:
            self._retry_count += 1
        if self.state == State.IDLE:
            self._retry_count = 0
        logger.info(f"FSM: {old.value} --{event}--> {self.state.value}")
        return self.state

    @property
    def retries_exhausted(self) -> bool:
        return self._retry_count >= self._max_retries

    def reset(self) -> None:
        self.state = State.IDLE
        self._retry_count = 0
