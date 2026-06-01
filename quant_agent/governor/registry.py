"""ArtifactRegistry — JSON 文件存储的版本管理."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..core.types import ArtifactRecord

logger = logging.getLogger(__name__)


class ArtifactRegistry:
    """Artifact 注册表.

    每个 cluster 一个 JSON 文件，记录所有版本的量化产物。
    """

    def __init__(self, registry_dir: str) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)

    def _cluster_path(self, cluster_id: str) -> Path:
        return self.registry_dir / f"{cluster_id}.json"

    def _load_cluster(self, cluster_id: str) -> list[dict]:
        path = self._cluster_path(cluster_id)
        if not path.exists():
            return []
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_cluster(self, cluster_id: str, records: list[dict]) -> None:
        path = self._cluster_path(cluster_id)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2, default=str)

    def register(self, artifact: ArtifactRecord) -> None:
        """注册新的 artifact."""
        records = self._load_cluster(artifact.cluster_id)
        records.append(asdict(artifact))
        self._save_cluster(artifact.cluster_id, records)
        logger.info(f"Registered artifact: {artifact.artifact_id}")

    def get_stable(self, cluster_id: str) -> Optional[ArtifactRecord]:
        """获取当前 stable 版本."""
        records = self._load_cluster(cluster_id)
        for r in reversed(records):
            if r.get("status") == "stable":
                return self._dict_to_record(r)
        return None

    def get_history(self, cluster_id: str) -> list[ArtifactRecord]:
        """获取所有历史记录."""
        records = self._load_cluster(cluster_id)
        return [self._dict_to_record(r) for r in records]

    def next_version(self, cluster_id: str) -> int:
        """下一个版本号."""
        records = self._load_cluster(cluster_id)
        if not records:
            return 1
        max_v = max(r.get("version", 0) for r in records)
        return max_v + 1

    def promote(self, artifact_id: str) -> None:
        """将 artifact 提升为 stable."""
        for path in self.registry_dir.glob("*.json"):
            cluster_id = path.stem
            records = self._load_cluster(cluster_id)
            modified = False
            for r in records:
                if r.get("artifact_id") == artifact_id:
                    r["status"] = "stable"
                    r["promoted_at"] = datetime.now().isoformat()
                    modified = True
                    logger.info(f"Promoted {artifact_id} to stable")
            if modified:
                self._save_cluster(cluster_id, records)
                return

    def rollback(self, artifact_id: str) -> None:
        """回滚 artifact."""
        for path in self.registry_dir.glob("*.json"):
            cluster_id = path.stem
            records = self._load_cluster(cluster_id)
            modified = False
            for r in records:
                if r.get("artifact_id") == artifact_id:
                    r["status"] = "rolled_back"
                    modified = True
                    logger.info(f"Rolled back {artifact_id}")
            if modified:
                self._save_cluster(cluster_id, records)
                return

    def _dict_to_record(self, d: dict) -> ArtifactRecord:
        """简单的 dict → ArtifactRecord 转换."""
        return ArtifactRecord(
            artifact_id=d.get("artifact_id", ""),
            cluster_id=d.get("cluster_id", "default"),
            version=d.get("version", 0),
            status=d.get("status", "candidate"),
            model_path=d.get("model_path", ""),
            created_at=d.get("created_at", ""),
            promoted_at=d.get("promoted_at"),
            decision_log=d.get("decision_log", []),
        )
