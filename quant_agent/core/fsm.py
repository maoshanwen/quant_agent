"""有限状态机 — 驱动 Agent 主循环.

核心流程:
Idle → Collecting → Finetuning → Planning → Quantizing → Evaluating
→ BenchMarking → Canary → Stable → Idle

渐进压缩 (top-down 探索):
  Evaluating ──floor_pass_compress──→ Diagnosing ──compress──→ Planning
  (eval 通过但还能继续压低 bits → 诊断哪些层可压 → 生成压缩 plan → 重新量化)

失败修复 (bottom-up 补救):
  Evaluating ──floor_fail──→ Diagnosing ──diagnosed──→ Attributing ──relax_retry──→ Planning
  (eval 失败 → 跳变检测 → 定向补救 → 重新量化)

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
    DIAGNOSING = "diagnosing"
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
        "floor_pass_compress": State.DIAGNOSING,  # eval 通过但还能继续压缩
        "floor_fail": State.DIAGNOSING,
    },
    State.BENCHMARKING: {
        "gain_ok": State.CANARY,
        "gain_fail": State.DIAGNOSING,
    },
    State.DIAGNOSING: {
        "diagnosed": State.ATTRIBUTING,   # 失败修复路径
        "compress": State.PLANNING,       # 渐进压缩路径 (不经过 Attributing, 不增加 retry)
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
