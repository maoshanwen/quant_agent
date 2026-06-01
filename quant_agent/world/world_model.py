"""WorldModel — 维护每簇流量统计、stable 版本、漂移检测."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ClusterStats:
    """单个任务簇的统计信息."""

    cluster_id: str
    total_requests: int = 0
    recent_requests: int = 0
    avg_input_len: float = 0.0
    avg_output_len: float = 0.0
    task_distribution: dict[str, float] = field(default_factory=dict)
    drift_score: float = 0.0
    last_updated: float = field(default_factory=time.time)
    stable_version: Optional[str] = None


class WorldModel:
    """世界模型 — Agent 对外部环境的认知.

    维护:
    - 每个簇的流量统计
    - 当前 stable 版本指针
    - 漂移指标
    """

    def __init__(self) -> None:
        self.clusters: dict[str, ClusterStats] = {}

    def get_or_create_cluster(self, cluster_id: str) -> ClusterStats:
        if cluster_id not in self.clusters:
            self.clusters[cluster_id] = ClusterStats(cluster_id=cluster_id)
            logger.info(f"New cluster registered: {cluster_id}")
        return self.clusters[cluster_id]

    def update_stats(
        self,
        cluster_id: str,
        request_count: int,
        avg_input_len: float,
        avg_output_len: float,
        task_dist: Optional[dict[str, float]] = None,
    ) -> None:
        stats = self.get_or_create_cluster(cluster_id)
        prev_dist = stats.task_distribution

        stats.total_requests += request_count
        stats.recent_requests = request_count
        stats.avg_input_len = avg_input_len
        stats.avg_output_len = avg_output_len
        stats.last_updated = time.time()

        if task_dist is not None:
            stats.task_distribution = task_dist
            stats.drift_score = self._compute_drift(prev_dist, task_dist)

    def _compute_drift(
        self, prev: dict[str, float], current: dict[str, float]
    ) -> float:
        """计算任务分布漂移 (简单 L1 距离)."""
        if not prev:
            return 0.0
        all_keys = set(prev.keys()) | set(current.keys())
        return sum(abs(prev.get(k, 0) - current.get(k, 0)) for k in all_keys) / 2

    def set_stable_version(self, cluster_id: str, version_id: str) -> None:
        stats = self.get_or_create_cluster(cluster_id)
        stats.stable_version = version_id

    def get_all_cluster_ids(self) -> list[str]:
        return list(self.clusters.keys())
