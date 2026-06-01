"""校准集管理 — 为量化提供校准数据."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from ..config.schema import AgentConfig

logger = logging.getLogger(__name__)


class CalibCurator:
    """校准数据策展器.

    M1: 静态池 — 从预下载的数据集加载。
    M2+: 动态池 — 从 trace 按簇采样，混合通用数据。
    """

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.data_dir = Path(config.calib_data_dir)

    def prepare(self, cluster_id: str) -> Optional[list]:
        """准备校准数据集.

        Returns:
            校准样本列表, 或 None (如果数据不可用)。
        """
        # M1: 尝试加载静态数据
        static_path = self.data_dir / f"{cluster_id}.jsonl"
        default_path = self.data_dir / "default.jsonl"

        for path in [static_path, default_path]:
            if path.exists():
                samples = self._load_jsonl(path)
                logger.info(f"Loaded {len(samples)} calib samples from {path}")
                return samples

        # 如果没有本地数据，返回空占位
        logger.warning(
            f"No calibration data found for cluster '{cluster_id}'. "
            "Using empty placeholder."
        )
        return []

    def _load_jsonl(self, path: Path) -> list:
        """加载 JSONL 格式的校准数据."""
        import json
        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        return samples
