"""有限状态机 — 驱动 Agent 主循环.

核心流程 (原子量化闭环版):
  Idle → Collecting → Finetuning → Planning → Quantizing → Tracing
       → Diagnosing → Evaluating → Benchmarking → ABTesting → Deploying → Stable
                   ↗ Compressing ↘ (渐进压缩循环)
       Diagnosing → Remediating → Planning (retry)
       Deploying → RollingBack → Idle

状态说明:
    TRACING     — AtomicQuantizer 执行量化 + 生命追踪, 输出 LifecycleTrace
    DIAGNOSING  — JumpDetector 跳变检测 + per-neuron 归因
    COMPRESSING — 渐进压缩: eval 通过后继续降 bits
    REMEDIATING — 闭环修复: eval/bench 失败后定向补救
    AB_TESTING  — 同样本 A/B 测试 (来自 deployment 模块)
    DEPLOYING   — 增量部署 + 版本快照 (来自 deployment 模块)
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
    TRACING = "tracing"
    DIAGNOSING = "diagnosing"
    COMPRESSING = "compressing"
    EVALUATING = "evaluating"
    BENCHMARKING = "benchmarking"
    AB_TESTING = "ab_testing"
    DEPLOYING = "deploying"
    REMEDIATING = "remediating"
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
        "artifact_built": State.TRACING,
    },
    State.TRACING: {
        "trace_done": State.DIAGNOSING,
    },
    State.DIAGNOSING: {
        "no_jumps": State.EVALUATING,
        "jumps_found": State.EVALUATING,
    },
    State.EVALUATING: {
        "floor_pass": State.BENCHMARKING,
        "floor_fail": State.REMEDIATING,
    },
    State.BENCHMARKING: {
        "gain_ok": State.AB_TESTING,
        "gain_fail": State.REMEDIATING,
    },
    State.AB_TESTING: {
        "ab_pass": State.DEPLOYING,
        "ab_fail": State.REMEDIATING,
    },
    State.DEPLOYING: {
        "deploy_ok": State.COMPRESSING,
        "deploy_fail": State.ROLLING_BACK,
    },
    State.COMPRESSING: {
        "can_compress": State.QUANTIZING,
        "fully_compressed": State.STABLE,
    },
    State.REMEDIATING: {
        "remediate_retry": State.PLANNING,
        "give_up": State.IDLE,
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
        self._compress_count = 0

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
        if self.state == State.REMEDIATING:
            self._retry_count += 1
        if self.state == State.IDLE:
            self._retry_count = 0
            self._compress_count = 0
        if self.state == State.COMPRESSING:
            self._compress_count += 1
        logger.info(f"FSM: {old.value} --{event}--> {self.state.value}")
        return self.state

    @property
    def retries_exhausted(self) -> bool:
        return self._retry_count >= self._max_retries

    def reset(self) -> None:
        self.state = State.IDLE
        self._retry_count = 0
        self._compress_count = 0
