"""IterationTrigger — 判断何时启动新一轮 adapt."""

from __future__ import annotations

import logging
import time
from typing import Optional

from ..config.schema import TriggerConfig
from .world_model import WorldModel

logger = logging.getLogger(__name__)


class IterationTrigger:
    """基于 WorldModel 状态判断是否触发 adapt.

    触发条件 (任一满足):
    1. 漂移超阈值
    2. 定时周期到达
    3. 新簇出现且 auto_trigger 开启
    """

    def __init__(self, config: TriggerConfig) -> None:
        self.config = config
        self._last_trigger_time: dict[str, float] = {}
        self._known_clusters: set[str] = set()

    def check(self, world: WorldModel) -> Optional[str]:
        """检查是否需要触发.

        Returns:
            需要 adapt 的 cluster_id，或 None。
        """
        now = time.time()

        for cid in world.get_all_cluster_ids():
            stats = world.clusters[cid]

            # 新簇
            if cid not in self._known_clusters:
                self._known_clusters.add(cid)
                if self.config.new_cluster_auto_trigger:
                    logger.info(f"Trigger: new cluster {cid}")
                    self._last_trigger_time[cid] = now
                    return cid

            # 漂移
            if (
                stats.drift_score >= self.config.drift_threshold
                and stats.recent_requests >= self.config.min_samples_for_drift
            ):
                logger.info(
                    f"Trigger: drift {stats.drift_score:.3f} >= "
                    f"{self.config.drift_threshold} for cluster {cid}"
                )
                self._last_trigger_time[cid] = now
                return cid

            # 定时
            last = self._last_trigger_time.get(cid, 0)
            interval_s = self.config.periodic_interval_hours * 3600
            if now - last >= interval_s:
                logger.info(f"Trigger: periodic for cluster {cid}")
                self._last_trigger_time[cid] = now
                return cid

        return None
