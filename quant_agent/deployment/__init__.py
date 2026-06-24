"""Deployment — 增量部署系统.

支持差分更新、A/B 测试和快速回滚。

核心组件:
    - DiffUpdater: 差分更新，只更新变化的层
    - ABTester: 同样本 A/B 测试
    - RollbackManager: 版本快照和回滚

使用示例:
    >>> from quant_agent.deployment import DiffUpdater, ABTester, RollbackManager
    >>>
    >>> # 差分更新
    >>> updater = DiffUpdater()
    >>> patch = updater.compute_diff(old_model, new_model, num_layers=32)
    >>> print(f"Changed layers: {len(patch.changed_layers)}")
    >>>
    >>> # A/B 测试
    >>> tester = ABTester()
    >>> result = tester.test_same_samples(model_a, model_b, samples, metric_fn)
    >>> print(f"A wins: {result.a_win_rate:.1%}")
    >>>
    >>> # 回滚
    >>> rollback = RollbackManager()
    >>> sid = rollback.snapshot(model_path, version="1.0.0")
    >>> rollback.rollback(sid, target_path)
"""

from .diff_updater import DiffUpdater, DiffPatch, LayerDiff, compute_layer_checksum
from .ab_tester import ABTester, ABResult, SampleComparison
from .rollback import RollbackManager, SnapshotMetadata, RollbackPlan

__all__ = [
    # DiffUpdater
    "DiffUpdater",
    "DiffPatch",
    "LayerDiff",
    "compute_layer_checksum",
    # ABTester
    "ABTester",
    "ABResult",
    "SampleComparison",
    # Rollback
    "RollbackManager",
    "SnapshotMetadata",
    "RollbackPlan",
]
