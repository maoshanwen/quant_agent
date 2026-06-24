"""DiffUpdater — 差分更新系统.

只更新变化的层，减少传输和加载成本。
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


@dataclass
class LayerDiff:
    """单层差异."""
    layer_idx: int
    has_change: bool
    weight_hash: Optional[str] = None
    weight_diff: Optional[dict] = None  # {"shape": [...], "delta": ...}
    metadata: dict = field(default_factory=dict)


@dataclass
class DiffPatch:
    """差异补丁."""
    base_version: str
    target_version: str
    changed_layers: list[int]
    diffs: list[LayerDiff]
    compression_ratio: float = 1.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """转为字典."""
        return {
            "base_version": self.base_version,
            "target_version": self.target_version,
            "changed_layers": self.changed_layers,
            "diffs": [self._layer_diff_to_dict(d) for d in self.diffs],
            "compression_ratio": self.compression_ratio,
            "metadata": self.metadata,
        }

    @staticmethod
    def _layer_diff_to_dict(diff: LayerDiff) -> dict:
        return {
            "layer_idx": diff.layer_idx,
            "has_change": diff.has_change,
            "weight_hash": diff.weight_hash,
            "metadata": diff.metadata,
        }

    def save(self, path: str | Path) -> None:
        """保存到文件."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

        logger.info(f"Saved diff patch to {path}")

    @classmethod
    def load(cls, path: str | Path) -> DiffPatch:
        """从文件加载."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        diffs = [
            LayerDiff(
                layer_idx=d["layer_idx"],
                has_change=d["has_change"],
                weight_hash=d.get("weight_hash"),
                metadata=d.get("metadata", {}),
            )
            for d in data["diffs"]
        ]

        return cls(
            base_version=data["base_version"],
            target_version=data["target_version"],
            changed_layers=data["changed_layers"],
            diffs=diffs,
            compression_ratio=data.get("compression_ratio", 1.0),
            metadata=data.get("metadata", {}),
        )


class DiffUpdater:
    """差分更新器.

    计算两个模型版本之间的差异，只更新变化的层。
    """

    def __init__(self):
        self._hash_cache: dict = {}

    def compute_diff(
        self,
        old_model,
        new_model,
        num_layers: int,
        layer_prefix: str = "layers",
    ) -> DiffPatch:
        """计算两个模型的差异.

        Args:
            old_model: 基础模型
            new_model: 新模型
            num_layers: 层数
            layer_prefix: 层名称前缀

        Returns:
            DiffPatch 差异补丁
        """
        try:
            import torch
        except ImportError:
            logger.error("PyTorch not available")
            return DiffPatch(
                base_version="unknown",
                target_version="unknown",
                changed_layers=[],
                diffs=[],
            )

        diffs = []
        changed_layers = []

        for layer_idx in range(num_layers):
            layer_diff = self._compute_layer_diff(
                old_model, new_model, layer_idx, layer_prefix
            )
            diffs.append(layer_diff)

            if layer_diff.has_change:
                changed_layers.append(layer_idx)

        # 计算压缩比
        compression_ratio = len(changed_layers) / num_layers if num_layers > 0 else 1.0

        return DiffPatch(
            base_version="base",
            target_version="target",
            changed_layers=changed_layers,
            diffs=diffs,
            compression_ratio=compression_ratio,
        )

    def _compute_layer_diff(
        self,
        old_model,
        new_model,
        layer_idx: int,
        layer_prefix: str,
    ) -> LayerDiff:
        """计算单层差异."""
        try:
            import torch
        except ImportError:
            return LayerDiff(layer_idx=layer_idx, has_change=False)

        # 查找该层的所有权重
        old_weights = self._get_layer_weights(old_model, layer_idx, layer_prefix)
        new_weights = self._get_layer_weights(new_model, layer_idx, layer_prefix)

        # 计算哈希
        old_hash = self._compute_weights_hash(old_weights)
        new_hash = self._compute_weights_hash(new_weights)

        has_change = old_hash != new_hash

        return LayerDiff(
            layer_idx=layer_idx,
            has_change=has_change,
            weight_hash=new_hash if has_change else old_hash,
            metadata={
                "num_parameters": sum(w.numel() for w in new_weights.values()),
            },
        )

    def _get_layer_weights(self, model, layer_idx: int, layer_prefix: str) -> dict[str, any]:
        """获取某一层的权重."""
        import torch

        weights = {}
        for name, module in model.named_modules():
            if f"{layer_prefix}.{layer_idx}" in name:
                if hasattr(module, "weight") and module.weight is not None:
                    weights[name] = module.weight.data
        return weights

    def _compute_weights_hash(self, weights: dict) -> str:
        """计算权重的哈希值."""
        import hashlib

        hasher = hashlib.sha256()

        # 按名称排序以确保一致性
        for name in sorted(weights.keys()):
            weight = weights[name]
            if hasattr(weight, "data_ptr"):
                # 转为 bytes
                import torch
                bytes_data = weight.data.cpu().numpy().tobytes()
                hasher.update(bytes_data)
            else:
                hasher.update(str(weight).encode())

        return hasher.hexdigest()[:16]

    def apply_patch(
        self,
        base_model,
        patch: DiffPatch,
        new_model_path: str,
    ) -> None:
        """应用补丁.

        注意：这里简化实现，实际需要加载新模型的部分权重。
        """
        logger.info(f"Applying patch: {len(patch.changed_layers)} layers changed")
        logger.info(f"Compression ratio: {patch.compression_ratio:.2%}")

        # 实际实现需要：
        # 1. 加载基础模型
        # 2. 对变化的层，加载新权重
        # 3. 保存为新模型

        # 这里简化为记录日志
        for layer_diff in patch.diffs:
            if layer_diff.has_change:
                logger.debug(f"Layer {layer_diff.layer_idx} changed")

    def estimate_transfer_size(self, patch: DiffPatch, layer_size_gb: float = 1.0) -> dict:
        """估算传输大小."""
        changed_size = len(patch.changed_layers) * layer_size_gb
        total_size = patch.compression_ratio * changed_size if patch.compression_ratio > 0 else changed_size

        return {
            "changed_layers": len(patch.changed_layers),
            "changed_size_gb": changed_size,
            "compression_ratio": patch.compression_ratio,
            "estimated_transfer_gb": total_size,
        }


def compute_layer_checksum(layer_state_dict: dict) -> str:
    """计算单层权重的校验和."""
    import hashlib

    hasher = hashlib.md5()

    for key in sorted(layer_state_dict.keys()):
        tensor = layer_state_dict[key]
        if hasattr(tensor, "numpy"):
            bytes_data = tensor.numpy().tobytes()
        else:
            bytes_data = str(tensor).encode()
        hasher.update(bytes_data)

    return hasher.hexdigest()
