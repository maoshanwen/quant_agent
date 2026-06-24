"""TraceRecorder — 记录单样本在各阶段的变化.

核心功能：
1. 记录每个阶段的 embedding/activation/metrics
2. 计算相邻阶段的变化（相似度、误差等）
3. 定位劣化点
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from .sample_id import SampleId, TracePoint, DegradationPoint

logger = logging.getLogger(__name__)


def _cosine_sim(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """计算余弦相似度."""
    try:
        import numpy as np
        a_arr = np.array(a) if isinstance(a, list) else a
        b_arr = np.array(b) if isinstance(b, list) else b
        if a_arr.ndim == 0:
            a_arr = a_arr.reshape(1)
        if b_arr.ndim == 0:
            b_arr = b_arr.reshape(1)
        dot = np.dot(a_arr.flatten(), b_arr.flatten())
        norm = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
        return float(dot / norm) if norm > 0 else 0.0
    except Exception:
        return 0.0


@dataclass
class SampleTrace:
    """单样本的完整追踪记录."""

    sample_id: SampleId
    points: list[TracePoint] = field(default_factory=list)
    degradations: list[DegradationPoint] = field(default_factory=list)

    def add_point(self, point: TracePoint) -> None:
        """添加追踪点."""
        self.points.append(point)
        # 检测与上一个点的劣化
        if len(self.points) >= 2:
            self._check_degradation(self.points[-2], point)

    def _check_degradation(self, prev: TracePoint, curr: TracePoint) -> None:
        """检测两个阶段之间是否有劣化."""
        # 检查 embedding 相似度
        if prev.embedding and curr.embedding:
            sim = _cosine_sim(prev.embedding, curr.embedding)
            if sim < 0.95:  # 相似度阈值
                severity = "high" if sim < 0.8 else ("medium" if sim < 0.9 else "low")
                self.degradations.append(DegradationPoint(
                    stage_from=prev.stage,
                    stage_to=curr.stage,
                    metric="cos_sim",
                    delta=1.0 - sim,
                    severity=severity,
                ))

        # 检查显式指标
        if prev.metrics and curr.metrics:
            for key, prev_val in prev.metrics.items():
                if key in curr.metrics:
                    curr_val = curr.metrics[key]
                    # 数值越小越好的指标（如 loss）
                    if "loss" in key.lower() or "error" in key.lower():
                        if curr_val > prev_val * 1.1:  # 下降 10%
                            self.degradations.append(DegradationPoint(
                                stage_from=prev.stage,
                                stage_to=curr.stage,
                                metric=key,
                                delta=curr_val - prev_val,
                                severity="medium",
                            ))
                    # 数值越大越好的指标（如 accuracy）
                    elif "acc" in key.lower() or "score" in key.lower():
                        if curr_val < prev_val * 0.9:  # 下降 10%
                            self.degradations.append(DegradationPoint(
                                stage_from=prev.stage,
                                stage_to=curr.stage,
                                metric=key,
                                delta=curr_val - prev_val,
                                severity="medium",
                            ))

    def get_degradation_points(self) -> list[DegradationPoint]:
        """获取所有劣化点."""
        return self.degradations

    def to_dict(self) -> dict:
        """转为字典用于存储."""
        return {
            "sample_id": str(self.sample_id),
            "points": [p.to_dict() for p in self.points],
            "degradations": [d.to_dict() for d in self.degradations],
        }

    @classmethod
    def from_dict(cls, d: dict) -> SampleTrace:
        """从字典恢复."""
        from .sample_id import SampleId
        return cls(
            sample_id=SampleId.from_string(d["sample_id"]),
            points=[TracePoint.from_dict(p) for p in d.get("points", [])],
            degradations=[DegradationPoint.from_dict(dg) for dg in d.get("degradations", [])],
        )


class TraceRecorder:
    """追踪记录器：记录和管理样本追踪数据.

    使用方式:
        >>> recorder = TraceRecorder()
        >>> sid = SampleId.create("user_123", "打开空调")
        >>> recorder.start_trace(sid, {"content": "打开空调"})
        >>> recorder.record_stage(sid, "embedding", {"dim": 4096}, embedding=[...])
        >>> recorder.record_stage(sid, "layer_0", {"output": ...})
        >>> trace = recorder.get_trace(sid)
    """

    def __init__(self):
        self._traces: dict[str, SampleTrace] = {}

    def start_trace(self, sample_id: SampleId, initial_data: Optional[dict] = None) -> None:
        """开始追踪一个样本."""
        key = str(sample_id)
        if key in self._traces:
            logger.warning(f"Trace for {sample_id} already exists, overwriting")

        self._traces[key] = SampleTrace(sample_id=sample_id)
        # 添加初始点
        self._traces[key].add_point(TracePoint(
            stage="raw_input",
            timestamp=sample_id.timestamp,
            data=initial_data or {},
        ))

    def record_stage(
        self,
        sample_id: SampleId,
        stage: str,
        data: dict,
        embedding: Optional[list[float]] = None,
        activation: Optional[list[float]] = None,
        metrics: Optional[dict] = None,
    ) -> None:
        """记录某个阶段的状态."""
        key = str(sample_id)
        if key not in self._traces:
            logger.warning(f"No trace found for {sample_id}, starting new trace")
            self.start_trace(sample_id)

        import time
        point = TracePoint(
            stage=stage,
            timestamp=time.time(),
            data=data,
            embedding=embedding,
            activation=activation,
            metrics=metrics or {},
        )
        self._traces[key].add_point(point)

    def get_trace(self, sample_id: SampleId) -> Optional[SampleTrace]:
        """获取完整追踪记录."""
        return self._traces.get(str(sample_id))

    def get_all_traces(self) -> list[SampleTrace]:
        """获取所有追踪记录."""
        return list(self._traces.values())

    def get_degraded_samples(self, severity_threshold: str = "low") -> list[SampleTrace]:
        """获取有劣化的样本.

        Args:
            severity_threshold: 最低严重程度 ("low", "medium", "high")
        """
        severity_order = {"low": 0, "medium": 1, "high": 2}
        threshold = severity_order.get(severity_threshold, 0)

        degraded = []
        for trace in self._traces.values():
            for deg in trace.degradations:
                if severity_order.get(deg.severity, 0) >= threshold:
                    degraded.append(trace)
                    break
        return degraded

    def clear(self) -> None:
        """清空所有追踪."""
        self._traces.clear()

    def get_statistics(self) -> dict:
        """获取统计信息."""
        total = len(self._traces)
        degraded_count = len(self.get_degraded_samples("low"))

        # 统计各阶段的劣化分布
        stage_degradations = defaultdict(int)
        for trace in self._traces.values():
            for deg in trace.degradations:
                stage_degradations[deg.stage_to] += 1

        return {
            "total_samples": total,
            "degraded_samples": degraded_count,
            "degradation_rate": degraded_count / total if total > 0 else 0,
            "stage_degradations": dict(stage_degradations),
        }
