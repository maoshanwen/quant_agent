"""LearnedTriggerPolicy — 可学习的自适应触发策略.

核心思想:
    Agent 不只是按固定阈值触发适应，而是从历史适应经验中学会"何时干预"。
    输入: 近 N 个 episode 的任务表现特征向量
    输出: trigger probability (是否触发 LoRA-QAT 适应)
    训练: 在线 bandit 反馈 — 触发后观测 score delta 作为 reward，REINFORCE 更新

特征维度 (8维):
    0: 近窗口成功率均值 (越低 → 越可能需要干预)
    1: 成功率滑动梯度 (负斜率 → 正在恶化)
    2: 失败模式分布熵 (高熵 → 失败分散; 低熵 → 集中在某类任务)
    3: 距上次触发的 episode 数 (归一化)
    4: 当前任务域的平均难度 (L1-L4 归一化)
    5: 近窗口 score 方差 (高方差 → 不稳定)
    6: 连续无触发 episode 占比 (长时间未干预信号)
    7: 上次适应的 reward (正 → 上次干预有效; 负 → 干预浪费)
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ============================================================
# 特征提取
# ============================================================

FEATURE_DIM = 8


def extract_trigger_features(
    success_history: list[float],
    failure_domain_entropy: float,
    episodes_since_trigger: int,
    avg_task_difficulty: float,
    last_trigger_reward: float,
    window_size: int = 20,
) -> np.ndarray:
    """从历史表现提取触发特征向量.

    Args:
        success_history: 近 N 个 episode 的成功率 (0/1 或连续 score).
        failure_domain_entropy: 失败样本的任务域分布熵 (归一化到 [0,1]).
        episodes_since_trigger: 距上次触发的 episode 数.
        avg_task_difficulty: 当前批次任务的平均难度 (L1=0.25, L2=0.5, L3=0.75, L4=1.0).
        last_trigger_reward: 上次触发适应后的 score delta (若无则为 0).
        window_size: 滑动窗口大小.

    Returns:
        shape (FEATURE_DIM,) 的特征向量.
    """
    recent = success_history[-window_size:] if success_history else [0.5]
    n = len(recent)

    # 0: 成功率均值
    mean_success = float(np.mean(recent))

    # 1: 成功率滑动梯度 (线性拟合斜率)
    if n >= 3:
        x = np.arange(n, dtype=np.float32)
        y = np.array(recent, dtype=np.float32)
        slope = float(np.polyfit(x, y, 1)[0])
        slope = np.clip(slope, -1.0, 1.0)
    else:
        slope = 0.0

    # 2: 失败模式分布熵 (已在外部计算, 归一化到 [0,1])
    entropy_norm = float(np.clip(failure_domain_entropy, 0.0, 1.0))

    # 3: 距上次触发的 episode 数 (归一化, 用 sigmoid 压缩到 [0,1])
    time_since = 1.0 / (1.0 + math.exp(-0.1 * (episodes_since_trigger - 50)))

    # 4: 平均任务难度
    difficulty = float(np.clip(avg_task_difficulty, 0.0, 1.0))

    # 5: 近窗口 score 方差
    variance = float(np.var(recent)) if n > 1 else 0.0

    # 6: 连续无触发 episode 占比
    total_episodes = max(len(success_history), 1)
    no_trigger_ratio = min(episodes_since_trigger / total_episodes, 1.0)

    # 7: 上次适应的 reward (tanh 压缩到 [-1,1])
    reward_signal = float(np.tanh(last_trigger_reward))

    return np.array([
        mean_success,
        slope,
        entropy_norm,
        time_since,
        difficulty,
        variance,
        no_trigger_ratio,
        reward_signal,
    ], dtype=np.float32)


# ============================================================
# 可学习触发策略
# ============================================================

class LearnedTriggerPolicy:
    """基于 REINFORCE 的可学习触发策略.

    结构: 2层 MLP (FEATURE_DIM -> hidden -> 1) + sigmoid
    更新: 每次触发后观测 reward, 用 policy gradient 更新
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        learning_rate: float = 0.01,
        trigger_cost: float = 0.1,
        exploration_eps: float = 0.1,
        seed: Optional[int] = None,
    ):
        """
        Args:
            hidden_dim: MLP 隐藏层维度.
            learning_rate: 策略梯度学习率.
            trigger_cost: 每次触发的代价惩罚 (避免频繁触发).
            exploration_eps: epsilon-greedy 探索率.
            seed: 随机种子.
        """
        self.hidden_dim = hidden_dim
        self.lr = learning_rate
        self.trigger_cost = trigger_cost
        self.eps = exploration_eps

        rng = np.random.RandomState(seed)
        # Xavier 初始化
        scale1 = math.sqrt(2.0 / (FEATURE_DIM + hidden_dim))
        scale2 = math.sqrt(2.0 / (hidden_dim + 1))
        self.W1 = rng.randn(FEATURE_DIM, hidden_dim).astype(np.float32) * scale1
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.randn(hidden_dim, 1).astype(np.float32) * scale2
        self.b2 = np.zeros(1, dtype=np.float32)

        # 历史统计
        self._total_triggers = 0
        self._total_decisions = 0
        self._reward_history: list[float] = []

    # ---- 前向传播 ----

    def _forward(self, x: np.ndarray) -> tuple[float, dict]:
        """MLP 前向, 返回 trigger probability 和中间缓存.

        Args:
            x: shape (FEATURE_DIM,)
        Returns:
            (prob, cache) cache 用于反向传播.
        """
        z1 = x @ self.W1 + self.b1          # (hidden,)
        h1 = np.tanh(z1)                     # (hidden,)
        z2 = h1 @ self.W2 + self.b2          # (1,)
        prob = 1.0 / (1.0 + math.exp(-float(z2[0])))  # sigmoid
        cache = {"x": x, "z1": z1, "h1": h1, "prob": prob}
        return prob, cache

    # ---- 决策接口 ----

    def should_trigger(
        self,
        success_history: list[float],
        failure_domain_entropy: float = 0.5,
        episodes_since_trigger: int = 0,
        avg_task_difficulty: float = 0.5,
        last_trigger_reward: float = 0.0,
    ) -> tuple[bool, float]:
        """判断是否触发适应.

        Returns:
            (trigger: bool, prob: float)
        """
        features = extract_trigger_features(
            success_history=success_history,
            failure_domain_entropy=failure_domain_entropy,
            episodes_since_trigger=episodes_since_trigger,
            avg_task_difficulty=avg_task_difficulty,
            last_trigger_reward=last_trigger_reward,
        )
        prob, _ = self._forward(features)
        self._total_decisions += 1

        # epsilon-greedy 探索
        rng = np.random.random()
        if rng < self.eps:
            decision = rng < 0.5  # 随机决策
        else:
            decision = prob > 0.5

        if decision:
            self._total_triggers += 1

        return bool(decision), float(prob)

    # ---- 策略更新 (REINFORCE) ----

    def update(self, reward: float, cache: Optional[dict] = None) -> None:
        """用 REINFORCE 更新策略参数.

        Args:
            reward: 本次触发的实际 reward = post_score - pre_score - trigger_cost.
            cache: 前向传播的缓存 (若无则跳过更新).
        """
        if cache is None:
            return

        net_reward = reward - self.trigger_cost
        self._reward_history.append(net_reward)

        x = cache["x"]
        h1 = cache["h1"]
        prob = cache["prob"]

        # Policy gradient: grad_log_pi * reward
        # sigmoid 的 grad_log_pi = (action - prob)
        action = 1.0 if net_reward > 0 else 0.0
        grad_log_prob = action - prob  # scalar

        # 反向传播
        # dL/dW2 = h1^T * grad_log_prob * reward
        grad_W2 = np.outer(h1, grad_log_prob * net_reward) * self.lr
        grad_b2 = grad_log_prob * net_reward * self.lr

        # dL/dh1 = W2 * grad_log_prob * reward
        grad_h1 = (self.W2.flatten() * grad_log_prob * net_reward)
        # tanh 导数: 1 - h1^2
        grad_z1 = grad_h1 * (1 - h1 ** 2)
        grad_W1 = np.outer(x, grad_z1) * self.lr
        grad_b1 = grad_z1 * self.lr

        # 梯度裁剪 (防止单步更新过大)
        max_grad = 1.0
        grad_W1 = np.clip(grad_W1, -max_grad, max_grad)
        grad_b1 = np.clip(grad_b1, -max_grad, max_grad)
        grad_W2 = np.clip(grad_W2, -max_grad, max_grad)
        grad_b2 = np.clip(grad_b2, -max_grad, max_grad)

        self.W1 += grad_W1
        self.b1 += grad_b1
        self.W2 += grad_W2
        self.b2 += grad_b2

        logger.debug(
            f"TriggerPolicy update: reward={net_reward:.3f}, "
            f"prob={prob:.3f}, total_triggers={self._total_triggers}"
        )

    # ---- 状态持久化 ----

    def get_stats(self) -> dict:
        """返回策略统计信息."""
        return {
            "total_decisions": self._total_decisions,
            "total_triggers": self._total_triggers,
            "trigger_rate": (
                self._total_triggers / max(self._total_decisions, 1)
            ),
            "avg_reward": (
                float(np.mean(self._reward_history))
                if self._reward_history else 0.0
            ),
            "exploration_eps": self.eps,
        }

    def decay_exploration(self, decay_factor: float = 0.99) -> None:
        """衰减探索率 (随经验积累减少随机探索)."""
        self.eps *= decay_factor
        self.eps = max(self.eps, 0.01)  # 最低 1% 探索


# ============================================================
# 对比基线策略
# ============================================================

class FixedThresholdTrigger:
    """固定阈值触发 (当前 IterationTrigger 的逻辑封装)."""

    def __init__(self, error_threshold: float = 0.3):
        self.error_threshold = error_threshold

    def should_trigger(
        self,
        success_history: list[float],
        **kwargs,
    ) -> tuple[bool, float]:
        if not success_history:
            return False, 0.0
        recent = success_history[-10:]
        error_rate = 1.0 - float(np.mean(recent))
        prob = error_rate
        return error_rate > self.error_threshold, prob


class PeriodicTrigger:
    """固定周期触发."""

    def __init__(self, period: int = 100):
        self.period = period
        self._count = 0

    def should_trigger(
        self,
        success_history: list[float],
        episodes_since_trigger: int = 0,
        **kwargs,
    ) -> tuple[bool, float]:
        self._count += 1
        if episodes_since_trigger >= self.period:
            return True, 1.0
        return False, episodes_since_trigger / self.period


class RandomTrigger:
    """随机触发 (消融基线)."""

    def __init__(self, trigger_prob: float = 0.2):
        self.trigger_prob = trigger_prob

    def should_trigger(
        self,
        success_history: list[float],
        **kwargs,
    ) -> tuple[bool, float]:
        decision = np.random.random() < self.trigger_prob
        return bool(decision), self.trigger_prob
