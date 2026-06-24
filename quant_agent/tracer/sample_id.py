"""SampleId — 单样本唯一标识系统.

用于链式追踪：每条数据在流程中的变化都需要唯一标识。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class SampleId:
    """样本唯一标识.

    设计原则：
    - user_id: 用户/设备标识，用于关联同用户的不同请求
    - timestamp: 时间戳，用于时序分析
    - seq_hash: 内容哈希，用于去重和同内容关联

    示例:
        >>> sid = SampleId.create("user_123", "打开空调到26度")
        >>> sid.user_id
        'user_123'
        >>> sid.timestamp > 0
        True
    """

    user_id: str
    timestamp: float
    seq_hash: str

    @classmethod
    def create(cls, user_id: str, content: str, timestamp: Optional[float] = None) -> SampleId:
        """从内容创建 SampleId.

        Args:
            user_id: 用户/设备标识
            content: 输入内容（用于计算 hash）
            timestamp: 时间戳（默认当前时间）
        """
        ts = timestamp or time.time()
        seq_hash = cls._compute_hash(content)
        return cls(user_id=user_id, timestamp=ts, seq_hash=seq_hash)

    @staticmethod
    def _compute_hash(content: str) -> str:
        """计算内容哈希."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    def __str__(self) -> str:
        return f"{self.user_id}:{self.timestamp}:{self.seq_hash}"

    @classmethod
    def from_string(cls, s: str) -> SampleId:
        """从字符串解析."""
        parts = s.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid SampleId string: {s}")
        return cls(user_id=parts[0], timestamp=float(parts[1]), seq_hash=parts[2])


@dataclass
class TracePoint:
    """追踪点：记录某个阶段的状态."""

    stage: str  # "raw_input", "embedding", "layer_N", "quantized", "output"
    timestamp: float
    data: dict = field(default_factory=dict)

    # 可选的向量数据（用于计算相似度）
    embedding: Optional[list[float]] = None
    activation: Optional[list[float]] = None

    # 质量指标
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """转为字典用于存储."""
        return {
            "stage": self.stage,
            "timestamp": self.timestamp,
            "data": self.data,
            "embedding": self.embedding,
            "activation": self.activation,
            "metrics": self.metrics,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TracePoint:
        """从字典恢复."""
        return cls(
            stage=d["stage"],
            timestamp=d["timestamp"],
            data=d.get("data", {}),
            embedding=d.get("embedding"),
            activation=d.get("activation"),
            metrics=d.get("metrics", {}),
        )


@dataclass
class DegradationPoint:
    """劣化点：记录性能下降的位置."""

    stage_from: str
    stage_to: str
    layer_idx: Optional[int] = None
    neuron_idx: Optional[int] = None
    metric: str = "cos_sim"  # "cos_sim", "mse", "kl_div"
    delta: float = 0.0
    severity: str = "medium"  # "low", "medium", "high"

    def to_dict(self) -> dict:
        return {
            "stage_from": self.stage_from,
            "stage_to": self.stage_to,
            "layer_idx": self.layer_idx,
            "neuron_idx": self.neuron_idx,
            "metric": self.metric,
            "delta": self.delta,
            "severity": self.severity,
        }

    @classmethod
    def from_dict(cls, d: dict) -> DegradationPoint:
        return cls(
            stage_from=d["stage_from"],
            stage_to=d["stage_to"],
            layer_idx=d.get("layer_idx"),
            neuron_idx=d.get("neuron_idx"),
            metric=d.get("metric", "cos_sim"),
            delta=d.get("delta", 0.0),
            severity=d.get("severity", "medium"),
        )
