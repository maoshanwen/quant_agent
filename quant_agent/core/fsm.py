"""有限状态机 — 驱动 Agent 主循环.

核心流程 (链式追踪版本):
Idle → Collecting → Tracing → AtomicDiag → Planning → Quantizing → Evaluating
→ ABTesting → Deploying → Stable → Idle
                → Attributing → Planning (retry)
          Deploying → RollingBack → Idle

新增状态:
    - TRACING: 单样本链式追踪
    - ATOMIC_DIAG: 原子级诊断 (神经元/通道/Token)
    - AB_TESTING: 同样本 A/B 测试
    - DEPLOYING: 增量部署
"""

from __future__ import annotations

import logging
from enum import Enum

logger = logging.getLogger(__name__)


class State(Enum):
    IDLE = "idle"
    COLLECTING = "collecting"
    TRACING = "tracing"           # NEW: 链式追踪
    ATOMIC_DIAG = "atomic_diag"  # NEW: 原子级诊断
    FINETUNING = "finetuning"
    PLANNING = "planning"
    QUANTIZING = "quantizing"
    EVALUATING = "evaluating"
    BENCHMARKING = "benchmarking"
    AB_TESTING = "ab_testing"    # NEW: A/B 测试
    DEPLOYING = "deploying"      # NEW: 增量部署
    ATTRIBUTING = "attributing"
    CANARY = "canary"
    ROLLING_BACK = "rolling_back"
    STABLE = "stable"


TRANSITIONS: dict[State, dict[str, State]] = {
    State.IDLE: {
        "trigger": State.COLLECTING,
    },
    State.COLLECTING: {
        "calib_ready": State.TRACING,  # 先追踪再诊断
    },
    State.TRACING: {
        "trace_done": State.ATOMIC_DIAG,  # 追踪完成后做原子诊断
    },
    State.ATOMIC_DIAG: {
        "diag_done": State.FINETUNING,  # 诊断完成后微调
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
        "gain_ok": State.AB_TESTING,  # 先 A/B 测试
        "gain_fail": State.ATTRIBUTING,
    },
    State.AB_TESTING: {
        "ab_pass": State.DEPLOYING,   # 测试通过后部署
        "ab_fail": State.ATTRIBUTING,
    },
    State.DEPLOYING: {
        "deploy_ok": State.STABLE,
        "deploy_fail": State.ROLLING_BACK,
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

    def __init__(self, use_atomic_pipeline: bool = False) -> None:
        """
        Args:
            use_atomic_pipeline: 是否启用原子级管道（链式追踪+原子诊断）
        """
        self.state = State.IDLE
        self._retry_count = 0
        self._max_retries = 3
        self._use_atomic_pipeline = use_atomic_pipeline

        # 如果启用原子管道，修改部分转换
        if use_atomic_pipeline:
            # 覆盖 COLLECTING → TRACING
            TRANSITIONS[State.COLLECTING] = {"calib_ready": State.TRACING}
            # TRACING → ATOMIC_DIAG
            TRANSITIONS[State.TRACING] = {"trace_done": State.ATOMIC_DIAG}
            # ATOMIC_DIAG → FINETUNING
            TRANSITIONS[State.ATOMIC_DIAG] = {"diag_done": State.FINETUNING}
            # BENCHMARKING → AB_TESTING
            TRANSITIONS[State.BENCHMARKING] = {"gain_ok": State.AB_TESTING, "gain_fail": State.ATTRIBUTING}
            # AB_TESTING → DEPLOYING
            TRANSITIONS[State.AB_TESTING] = {"ab_pass": State.DEPLOYING, "ab_fail": State.ATTRIBUTING}
            # DEPLOYING → STABLE
            TRANSITIONS[State.DEPLOYING] = {"deploy_ok": State.STABLE, "deploy_fail": State.ROLLING_BACK}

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

    def enable_atomic_pipeline(self) -> None:
        """启用原子级管道."""
        self._use_atomic_pipeline = True
        # 更新转换
        TRANSITIONS[State.COLLECTING] = {"calib_ready": State.TRACING}
        TRANSITIONS[State.TRACING] = {"trace_done": State.ATOMIC_DIAG}
        TRANSITIONS[State.ATOMIC_DIAG] = {"diag_done": State.FINETUNING}
        TRANSITIONS[State.BENCHMARKING] = {"gain_ok": State.AB_TESTING, "gain_fail": State.ATTRIBUTING}
        TRANSITIONS[State.AB_TESTING] = {"ab_pass": State.DEPLOYING, "ab_fail": State.ATTRIBUTING}
        TRANSITIONS[State.DEPLOYING] = {"deploy_ok": State.STABLE, "deploy_fail": State.ROLLING_BACK}
        logger.info("Atomic pipeline enabled: TRACING → ATOMIC_DIAG → AB_TESTING → DEPLOYING")
