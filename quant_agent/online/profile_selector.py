"""ProfileSelector — 在线推理时选择最佳量化 profile.

M3+ 阶段实现。根据请求特征和 ArtifactRegistry 选择
最适合的量化版本。
"""

from __future__ import annotations


class ProfileSelector:
    """量化 Profile 选择器 (M3+ stub)."""

    def select(self, cluster_id: str, request_metadata: dict) -> str:
        """选择最优 profile.

        Returns:
            artifact_id
        """
        raise NotImplementedError("ProfileSelector is M3+ feature")
