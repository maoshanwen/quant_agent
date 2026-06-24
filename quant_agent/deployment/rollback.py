"""RollbackManager — 版本快照和回滚系统.

创建模型版本快照，支持快速回滚。
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import time

logger = logging.getLogger(__name__)


@dataclass
class SnapshotMetadata:
    """快照元数据."""
    snapshot_id: str
    version: str
    timestamp: float
    model_path: str
    size_gb: float
    metrics: dict = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "snapshot_id": self.snapshot_id,
            "version": self.version,
            "timestamp": self.timestamp,
            "model_path": self.model_path,
            "size_gb": self.size_gb,
            "metrics": self.metrics,
            "tags": self.tags,
        }

    @classmethod
    def from_dict(cls, d: dict) -> SnapshotMetadata:
        return cls(
            snapshot_id=d["snapshot_id"],
            version=d["version"],
            timestamp=d["timestamp"],
            model_path=d["model_path"],
            size_gb=d.get("size_gb", 0.0),
            metrics=d.get("metrics", {}),
            tags=d.get("tags", []),
        )


@dataclass
class RollbackPlan:
    """回滚计划."""
    target_snapshot_id: str
    reason: str
    safety_checks: list[str] = field(default_factory=list)


class RollbackManager:
    """版本快照和回滚管理器.

    功能：
    1. 创建模型版本快照
    2. 管理快照生命周期
    3. 执行安全回滚
    """

    def __init__(self, snapshots_dir: str = "snapshots/"):
        self.snapshots_dir = Path(snapshots_dir)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self._index_path = self.snapshots_dir / "index.json"
        self._snapshots: dict[str, SnapshotMetadata] = {}
        self._load_index()

    def _load_index(self) -> None:
        """加载快照索引."""
        if self._index_path.exists():
            try:
                with open(self._index_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for sid, meta in data.get("snapshots", {}).items():
                    self._snapshots[sid] = SnapshotMetadata.from_dict(meta)
                logger.info(f"Loaded {len(self._snapshots)} snapshots")
            except Exception as e:
                logger.warning(f"Failed to load snapshot index: {e}")

    def _save_index(self) -> None:
        """保存快照索引."""
        index_data = {
            "snapshots": {
                sid: meta.to_dict()
                for sid, meta in self._snapshots.items()
            },
            "last_updated": time.time(),
        }

        with open(self._index_path, "w", encoding="utf-8") as f:
            json.dump(index_data, f, indent=2)

    def snapshot(
        self,
        model_path: str,
        version: str,
        size_gb: float = 0.0,
        metrics: Optional[dict] = None,
        tags: Optional[list[str]] = None,
    ) -> str:
        """创建模型快照.

        Args:
            model_path: 模型路径
            version: 版本号
            size_gb: 模型大小（GB）
            metrics: 性能指标
            tags: 标签（如 "stable", "canary"）

        Returns:
            快照 ID
        """
        model_path = Path(model_path)

        # 生成快照 ID
        timestamp = time.time()
        snapshot_id = f"{version}_{int(timestamp)}"

        # 创建快照目录
        snapshot_dir = self.snapshots_dir / snapshot_id
        snapshot_dir.mkdir(exist_ok=True)

        # 复制模型文件
        if model_path.is_dir():
            dest_path = snapshot_dir / "model"
            if dest_path.exists():
                shutil.rmtree(dest_path)
            shutil.copytree(model_path, dest_path)
        elif model_path.is_file():
            dest_path = snapshot_dir / model_path.name
            shutil.copy2(model_path, dest_path)
        else:
            logger.warning(f"Model path not found: {model_path}")

        # 创建元数据
        metadata = SnapshotMetadata(
            snapshot_id=snapshot_id,
            version=version,
            timestamp=timestamp,
            model_path=str(model_path),
            size_gb=size_gb,
            metrics=metrics or {},
            tags=tags or [],
        )

        self._snapshots[snapshot_id] = metadata
        self._save_index()

        logger.info(f"Created snapshot {snapshot_id} for version {version}")
        return snapshot_id

    def rollback(self, snapshot_id: str, target_path: str) -> bool:
        """回滚到指定快照.

        Args:
            snapshot_id: 快照 ID
            target_path: 目标路径

        Returns:
            是否成功
        """
        if snapshot_id not in self._snapshots:
            logger.error(f"Snapshot {snapshot_id} not found")
            return False

        snapshot_dir = self.snapshots_dir / snapshot_id
        if not snapshot_dir.exists():
            logger.error(f"Snapshot directory not found: {snapshot_dir}")
            return False

        target_path = Path(target_path)

        # 备份当前版本（如果存在）
        if target_path.exists():
            backup_path = target_path.parent / f"{target_path.name}.backup_{int(time.time())}"
            shutil.move(str(target_path), str(backup_path))
            logger.info(f"Backed up current version to {backup_path}")

        # 恢复快照
        model_in_snapshot = snapshot_dir / "model"
        if model_in_snapshot.exists():
            if model_in_snapshot.is_dir():
                shutil.copytree(model_in_snapshot, target_path)
            else:
                shutil.copy2(model_in_snapshot, target_path)
        else:
            # 可能是单个文件
            for file in snapshot_dir.iterdir():
                if file.is_file() and file.name != "metadata.json":
                    shutil.copy2(file, target_path / file.name)

        logger.info(f"Rolled back to snapshot {snapshot_id}")
        return True

    def get_snapshot(self, snapshot_id: str) -> Optional[SnapshotMetadata]:
        """获取快照元数据."""
        return self._snapshots.get(snapshot_id)

    def list_snapshots(
        self,
        version: Optional[str] = None,
        tag: Optional[str] = None,
        limit: int = 10,
    ) -> list[SnapshotMetadata]:
        """列出快照."""
        snapshots = list(self._snapshots.values())

        # 过滤
        if version:
            snapshots = [s for s in snapshots if s.version == version]
        if tag:
            snapshots = [s for s in snapshots if tag in s.tags]

        # 按时间降序
        snapshots.sort(key=lambda s: s.timestamp, reverse=True)

        return snapshots[:limit]

    def get_latest_stable(self) -> Optional[SnapshotMetadata]:
        """获取最新的 stable 快照."""
        stable_snapshots = [s for s in self._snapshots.values() if "stable" in s.tags]
        if stable_snapshots:
            stable_snapshots.sort(key=lambda s: s.timestamp, reverse=True)
            return stable_snapshots[0]
        return None

    def delete_snapshot(self, snapshot_id: str) -> bool:
        """删除快照."""
        if snapshot_id not in self._snapshots:
            logger.warning(f"Snapshot {snapshot_id} not found")
            return False

        # 检查是否是 stable
        metadata = self._snapshots[snapshot_id]
        if "stable" in metadata.tags:
            logger.warning(f"Cannot delete stable snapshot {snapshot_id}")
            return False

        # 删除文件
        snapshot_dir = self.snapshots_dir / snapshot_id
        if snapshot_dir.exists():
            shutil.rmtree(snapshot_dir)

        # 更新索引
        del self._snapshots[snapshot_id]
        self._save_index()

        logger.info(f"Deleted snapshot {snapshot_id}")
        return True

    def tag_snapshot(self, snapshot_id: str, tag: str) -> bool:
        """给快照打标签."""
        if snapshot_id not in self._snapshots:
            return False

        metadata = self._snapshots[snapshot_id]
        if tag not in metadata.tags:
            metadata.tags.append(tag)
            self._save_index()
            logger.info(f"Added tag '{tag}' to snapshot {snapshot_id}")
        return True

    def cleanup_old_snapshots(self, keep_count: int = 5) -> int:
        """清理旧快照，保留最近的 N 个."""
        snapshots = list(self._snapshots.values())
        snapshots.sort(key=lambda s: s.timestamp, reverse=True)

        # 分离 stable 和其他
        stable = [s for s in snapshots if "stable" in s.tags]
        others = [s for s in snapshots if "stable" not in s.tags]

        # 保留最近的 N 个非 stable 快照
        to_keep = others[:keep_count]
        to_delete = others[keep_count:]

        deleted = 0
        for snapshot in to_delete:
            if self.delete_snapshot(snapshot.snapshot_id):
                deleted += 1

        logger.info(f"Cleaned up {deleted} old snapshots, kept {len(to_keep)}")
        return deleted
