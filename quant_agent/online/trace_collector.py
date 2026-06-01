"""TraceCollector — 在线推理 trace 收集.

M3+ 阶段实现。收集推理请求的元数据，
供 WorldModel 分析流量模式和触发 adapt。
"""

from __future__ import annotations

from typing import Optional


class TraceCollector:
    """Trace 收集器 (M3+ stub)."""

    def record(
        self,
        cluster_id: str,
        input_len: int,
        output_len: int,
        latency_ms: float,
        metadata: Optional[dict] = None,
    ) -> None:
        raise NotImplementedError("TraceCollector is M3+ feature")

    def flush(self) -> None:
        raise NotImplementedError("TraceCollector is M3+ feature")
