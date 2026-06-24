"""TraceStore — 追踪数据的持久化存储.

提供：
1. 本地文件存储（JSON）
2. 查询接口（按用户/时间/劣化程度）
3. 数据导入导出
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .sample_id import SampleId
from .trace_recorder import SampleTrace
from .trace_recorder import TraceRecorder

logger = logging.getLogger(__name__)


class TraceStore:
    """追踪数据存储.

    将 TraceRecorder 的数据持久化到磁盘，支持后续分析。
    """

    def __init__(self, store_path: str | Path = "traces/"):
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)

        # 按日期组织：traces/YYYY-MM-DD/*.json
        from datetime import datetime
        self._date_dir = self.store_path / datetime.now().strftime("%Y-%m-%d")
        self._date_dir.mkdir(exist_ok=True)

    def save_trace(self, trace: SampleTrace, filename: Optional[str] = None) -> Path:
        """保存单条追踪记录."""
        if filename is None:
            # 使用 sample_id 作为文件名，替换特殊字符
            safe_id = str(trace.sample_id).replace("/", "_").replace(":", "_")
            filename = f"{safe_id}.json"

        filepath = self._date_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(trace.to_dict(), f, ensure_ascii=False, indent=2)

        logger.debug(f"Saved trace to {filepath}")
        return filepath

    def save_recorder(self, recorder: TraceRecorder, prefix: str = "batch") -> list[Path]:
        """保存 recorder 中的所有追踪."""
        saved_paths = []
        for trace in recorder.get_all_traces():
            safe_id = str(trace.sample_id).replace("/", "_").replace(":", "_")
            path = self.save_trace(trace, f"{prefix}_{safe_id}.json")
            saved_paths.append(path)
        return saved_paths

    def load_trace(self, filepath: str | Path) -> SampleTrace:
        """加载单条追踪记录."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return SampleTrace.from_dict(data)

    def load_by_user(self, user_id: str, limit: int = 100) -> list[SampleTrace]:
        """加载指定用户的所有追踪."""
        traces = []
        for file_path in self._date_dir.glob("*.json"):
            try:
                trace = self.load_trace(file_path)
                if trace.sample_id.user_id == user_id:
                    traces.append(trace)
                    if len(traces) >= limit:
                        break
            except Exception as e:
                logger.warning(f"Failed to load {file_path}: {e}")
        return traces

    def load_degraded(
        self,
        severity: str = "low",
        limit: int = 100
    ) -> list[SampleTrace]:
        """加载有劣化的追踪."""
        degraded = []
        severity_order = {"low": 0, "medium": 1, "high": 2}
        threshold = severity_order.get(severity, 0)

        for file_path in self._date_dir.glob("*.json"):
            try:
                trace = self.load_trace(file_path)
                for deg in trace.degradations:
                    if severity_order.get(deg.severity, 0) >= threshold:
                        degraded.append(trace)
                        break
                if len(degraded) >= limit:
                    break
            except Exception as e:
                logger.warning(f"Failed to load {file_path}: {e}")
        return degraded

    def get_statistics(self) -> dict:
        """获取存储统计."""
        all_files = list(self._date_dir.glob("*.json"))
        total = len(all_files)

        degraded_count = 0
        stage_counts = {}

        for file_path in all_files:
            try:
                trace = self.load_trace(file_path)
                if trace.degradations:
                    degraded_count += 1
                    for deg in trace.degradations:
                        stage_counts[deg.stage_to] = stage_counts.get(deg.stage_to, 0) + 1
            except Exception:
                pass

        return {
            "date_dir": str(self._date_dir),
            "total_files": total,
            "degraded_count": degraded_count,
            "degradation_rate": degraded_count / total if total > 0 else 0,
            "stage_degradations": stage_counts,
        }

    def export_csv(self, output_path: str | Path) -> None:
        """导出为 CSV 格式用于分析."""
        import csv

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "sample_id", "user_id", "timestamp", "seq_hash",
                "num_stages", "num_degradations", "worst_severity"
            ])

            for file_path in self._date_dir.glob("*.json"):
                try:
                    trace = self.load_trace(file_path)
                    worst = "none"
                    for deg in trace.degradations:
                        if deg.severity == "high":
                            worst = "high"
                            break
                        elif deg.severity == "medium" and worst != "high":
                            worst = "medium"
                        elif worst == "none":
                            worst = "low"

                    writer.writerow([
                        str(trace.sample_id),
                        trace.sample_id.user_id,
                        trace.sample_id.timestamp,
                        trace.sample_id.seq_hash,
                        len(trace.points),
                        len(trace.degradations),
                        worst,
                    ])
                except Exception as e:
                    logger.warning(f"Failed to export {file_path}: {e}")
