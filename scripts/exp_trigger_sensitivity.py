#!/usr/bin/env python3
"""
实验：可学习触发策略 vs 固定阈值/固定周期触发

场景：模拟任务分布漂移，对比三种触发策略的效果。
指标：触发次数、平均成功率、累积 reward。
超参实验：扫描 c_trigger。
"""

import torch
import numpy as np
import json
import os
from typing import List, Dict, Tuple


class TriggerEnv:
    """模拟任务分布漂移环境。"""
    
    def __init__(self, n_steps=200):
        self.n_steps = n_steps
        self.step = 0
        # 4 个任务阶段，模拟分布漂移
        self.phases = [
            ("wikitext", 0, 50),      # 阶段 1: 维基百科
            ("simuhome", 50, 100),    # 阶段 2: 智能家居（分布漂移）
            ("mixed", 100, 150),      # 阶段 3: 混合文本
            ("wikitext", 150, 200),   # 阶段 4: 回到维基百科
        ]
        self.current_phase = 0
        
    def reset(self):
        self.step = 0
        self.current_phase = 0
        
    def get_task_batch(self) -> str:
        """获取当前步骤的任务批次（返回任务类型）。"""
        for phase_name, start, end in self.phases:
            if start <= self.step < end:
                return phase_name
        return "unknown"
    
    def simulate_adaptation(self, adapted: bool) -> float:
        """
        模拟适应效果。
        如果分布漂移了但没适应，成功率下降。
        如果适应了，成功率恢复。
        """
        phase = self.get_task_batch()
        
        # 基础成功率（假设量化模型在 wikitext 上表现好）
        if phase == "wikitext":
            base_score = 0.85
        elif phase == "simuhome":
            base_score = 0.55  # 分布漂移，性能下降
        elif phase == "mixed":
            base_score = 0.60
        else:
            base_score = 0.70
        
        # 如果适应了，提升成功率
        if adapted:
            return min(base_score + 0.25, 0.95)
        else:
            return base_score
    
    def step_env(self):
        self.step += 1
    
    def is_done(self):
        return self.step >= self.n_steps


class FixedThresholdTrigger:
    """固定阈值触发：error rate > threshold 时触发。"""
    
    def __init__(self, threshold=0.3, c_trigger=0.1):
        self.threshold = threshold
        self.c_trigger = c_trigger
        self.trigger_count = 0
    
    def decide(self, state: Dict, train=True) -> bool:
        error_rate = 1.0 - state["success_rate"]
        if error_rate > self.threshold:
            self.trigger_count += 1
            return True
        return False


class FixedPeriodTrigger:
    """固定周期触发：每 N 步触发一次。"""
    
    def __init__(self, period=20, c_trigger=0.1):
        self.period = period
        self.c_trigger = c_trigger
        self.trigger_count = 0
        self.last_trigger = 0
    
    def decide(self, state: Dict, train=True) -> bool:
        if state["step"] - self.last_trigger >= self.period:
            self.trigger_count += 1
            self.last_trigger = state["step"]
            return True
        return False


class LearnableTrigger:
    """可学习触发策略：2 层 MLP + REINFORCE。"""
    
    def __init__(self, c_trigger=0.1, lr=0.01):
        self.c_trigger = c_trigger
        self.lr = lr
        
        # 策略网络：8 -> 32 -> 1
        self.policy = torch.nn.Sequential(
            torch.nn.Linear(8, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
            torch.nn.Sigmoid()
        )
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        
        self.trigger_count = 0
        self.log_probs = []
        self.rewards = []
    
    def extract_features(self, state: Dict) -> torch.Tensor:
        """提取 8 维状态特征。"""
        features = [
            state["success_rate"],
            state["success_rate_grad"],
            state["failure_entropy"],
            state["steps_since_trigger"] / 50.0,  # 归一化
            state["task_difficulty"],
            state["score_variance"],
            state["no_trigger_ratio"],
            state["last_reward"],
        ]
        return torch.tensor(features, dtype=torch.float32)
    
    def decide(self, state: Dict, train=True) -> bool:
        features = self.extract_features(state)
        prob_tensor = self.policy(features)
        prob = prob_tensor.item()
        
        if train:
            # 采样
            action = torch.bernoulli(prob_tensor).item()
            log_prob = torch.log(prob_tensor + 1e-8) if action == 1 else torch.log(1 - prob_tensor + 1e-8)
            self.log_probs.append(log_prob)
            
            if action == 1:
                self.trigger_count += 1
                return True
            return False
        else:
            # 推理时直接用概率阈值
            if prob > 0.5:
                self.trigger_count += 1
                return True
            return False
    
    def update(self, reward: float):
        """REINFORCE 更新。"""
        self.rewards.append(reward)
        
        if len(self.log_probs) > 0:
            # 只更新最近一次决策
            log_prob = self.log_probs[-1]
            loss = -log_prob * reward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


def run_experiment(trigger_policy, env: TriggerEnv, train=True) -> Dict:
    """运行一个 episode。"""
    env.reset()
    
    success_rates = []
    total_reward = 0.0
    trigger_count = 0
    
    # 状态追踪
    recent_scores = []
    last_trigger_step = 0
    last_reward = 0.0
    
    while not env.is_done():
        step = env.step
        
        # 计算状态
        success_rate = np.mean(recent_scores[-10:]) if recent_scores else 0.7
        success_grad = (recent_scores[-1] - recent_scores[-5]) / 5 if len(recent_scores) >= 5 else 0.0
        steps_since_trigger = step - last_trigger_step
        
        state = {
            "step": step,
            "success_rate": success_rate,
            "success_rate_grad": success_grad,
            "failure_entropy": 0.5,  # 简化
            "steps_since_trigger": steps_since_trigger,
            "task_difficulty": 0.5,
            "score_variance": np.var(recent_scores[-10:]) if len(recent_scores) >= 10 else 0.1,
            "no_trigger_ratio": steps_since_trigger / 50.0,
            "last_reward": last_reward,
        }
        
        # 决策
        should_trigger = trigger_policy.decide(state, train=train)
        
        # 执行
        score = env.simulate_adaptation(should_trigger)
        recent_scores.append(score)
        success_rates.append(score)
        
        # 计算 reward
        reward = score - (trigger_policy.c_trigger if should_trigger else 0.0)
        total_reward += reward
        last_reward = reward
        
        if should_trigger:
            trigger_count += 1
            last_trigger_step = step
        
        # 更新策略
        if train and hasattr(trigger_policy, "update"):
            trigger_policy.update(reward)
        
        env.step_env()
    
    return {
        "trigger_count": trigger_count,
        "avg_success_rate": np.mean(success_rates),
        "total_reward": total_reward,
    }


def main():
    # 超参数扫描
    c_trigger_values = [0.01, 0.05, 0.1, 0.2, 0.5]
    n_episodes = 50  # 每个配置跑多个 episode 取平均
    
    results = {
        "fixed_threshold": {"triggers": [], "success": [], "reward": []},
        "fixed_period": {"triggers": [], "success": [], "reward": []},
        "learnable": {},
    }
    
    env = TriggerEnv(n_steps=200)
    
    # 1. 固定阈值
    print("=== Fixed Threshold ===")
    for _ in range(n_episodes):
        trigger = FixedThresholdTrigger(threshold=0.3)
        result = run_experiment(trigger, env, train=False)
        results["fixed_threshold"]["triggers"].append(result["trigger_count"])
        results["fixed_threshold"]["success"].append(result["avg_success_rate"])
        results["fixed_threshold"]["reward"].append(result["total_reward"])
    
    print(f"  Triggers: {np.mean(results['fixed_threshold']['triggers']):.1f}")
    print(f"  Success: {np.mean(results['fixed_threshold']['success']):.3f}")
    print(f"  Reward: {np.mean(results['fixed_threshold']['reward']):.2f}")
    
    # 2. 固定周期
    print("\n=== Fixed Period ===")
    for _ in range(n_episodes):
        trigger = FixedPeriodTrigger(period=20)
        result = run_experiment(trigger, env, train=False)
        results["fixed_period"]["triggers"].append(result["trigger_count"])
        results["fixed_period"]["success"].append(result["avg_success_rate"])
        results["fixed_period"]["reward"].append(result["total_reward"])
    
    print(f"  Triggers: {np.mean(results['fixed_period']['triggers']):.1f}")
    print(f"  Success: {np.mean(results['fixed_period']['success']):.3f}")
    print(f"  Reward: {np.mean(results['fixed_period']['reward']):.2f}")
    
    # 3. 可学习触发（不同 c_trigger）
    print("\n=== Learnable Trigger ===")
    for c_trigger in c_trigger_values:
        print(f"\n  c_trigger = {c_trigger}")
        episode_results = {"triggers": [], "success": [], "reward": []}
        
        for ep in range(n_episodes):
            trigger = LearnableTrigger(c_trigger=c_trigger, lr=0.01)
            result = run_experiment(trigger, env, train=True)
            episode_results["triggers"].append(result["trigger_count"])
            episode_results["success"].append(result["avg_success_rate"])
            episode_results["reward"].append(result["total_reward"])
        
        results["learnable"][c_trigger] = {
            "triggers": np.mean(episode_results["triggers"]),
            "success": np.mean(episode_results["success"]),
            "reward": np.mean(episode_results["reward"]),
        }
        
        print(f"    Triggers: {results['learnable'][c_trigger]['triggers']:.1f}")
        print(f"    Success: {results['learnable'][c_trigger]['success']:.3f}")
        print(f"    Reward: {results['learnable'][c_trigger]['reward']:.2f}")
    
    # 保存
    output_path = "/home/wangsf/quant_agent_results/trigger_sensitivity.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
