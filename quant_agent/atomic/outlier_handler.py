"""OutlierHandler — Token 级异常值处理.

处理激活值中的异常值（outliers），这是量化精度损失的主要原因。

策略：
1. 检测：识别哪些 token/位置有异常值
2. 分离：将异常值单独处理
3. 补偿：用高精度或其他方式保留异常值信息
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch

logger = logging.getLogger(__name__)


@dataclass
class OutlierGroup:
    """异常值分组."""
    indices: list[int]  # 异常值的位置索引
    values: list[float]  # 异常值
    severity: str  # "low", "medium", "high"

    def to_dict(self) -> dict:
        return {
            "indices": self.indices,
            "values": self.values,
            "severity": self.severity,
        }


class OutlierDetector:
    """异常值检测器."""

    def __init__(self, method: str = "sigma3", threshold: float = 3.0):
        """初始化检测器.

        Args:
            method: 检测方法 ("sigma3", "iqr", "isolation_forest")
            threshold: 阈值（sigma 倍数或 IQR 倍数）
        """
        self.method = method
        self.threshold = threshold

    def detect(self, data) -> OutlierGroup:
        """检测异常值."""
        if self.method == "sigma3":
            return self._detect_sigma3(data)
        elif self.method == "iqr":
            return self._detect_iqr(data)
        elif self.method == "isolation_forest":
            return self._detect_isolation_forest(data)
        else:
            logger.warning(f"Unknown method {method}, using sigma3")
            return self._detect_sigma3(data)

    def _detect_sigma3(self, data) -> OutlierGroup:
        """使用 3-sigma 规则检测."""
        try:
            import numpy as np
        except ImportError:
            logger.warning("numpy not available")
            return OutlierGroup(indices=[], values=[], severity="low")

        if isinstance(data, list:
            data = np.array(data)

        mean = np.mean(data)
        std = np.std(data)
        z_scores = np.abs((data - mean) / std)

        outlier_mask = z_scores > self.threshold
        outlier_indices = np.where(outlier_mask)[0].tolist()
        outlier_values = data[outlier_mask].tolist()

        # 评估严重程度
        max_z = z_scores[outlier_mask].max() if outlier_mask.any() else 0
        if max_z > 5:
            severity = "high"
        elif max_z > 4:
            severity = "medium"
        else:
            severity = "low"

        return OutlierGroup(
            indices=outlier_indices,
            values=outlier_values,
            severity=severity,
        )

    def _detect_iqr(self, data) -> OutlierGroup:
        """使用 IQR (四分位距) 规则检测."""
        try:
            import numpy as np
        except ImportError:
            return OutlierGroup(indices=[], values=[], severity="low")

        if isinstance(data, list:
            data = np.array(data)

        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1

        lower_bound = q1 - self.threshold * iqr
        upper_bound = q3 + self.threshold * iqr

        outlier_mask = (data < lower_bound) | (data > upper_bound)
        outlier_indices = np.where(outlier_mask)[0].tolist()
        outlier_values = data[outlier_mask].tolist()

        return OutlierGroup(
            indices=outlier_indices,
            values=outlier_values,
            severity="medium",
        )

    def _detect_isolation_forest(self, data) -> OutlierGroup:
        """使用 Isolation Forest 检测."""
        try:
            from sklearn.ensemble import IsolationForest
            import numpy as np
        except ImportError:
            logger.warning("sklearn not available, falling back to sigma3")
            return self._detect_sigma3(data)

        if isinstance(data, list:
            data = np.array(data).reshape(-1, 1)
        else:
            data = data.reshape(-1, 1)

        clf = IsolationForest(contamination=0.1, random_state=42)
        outliers = clf.fit_predict(data)

        outlier_indices = np.where(outliers == -1)[0].tolist()

        return OutlierGroup(
            indices=outlier_indices,
            values=[],
            severity="medium",
        )


class OutlierHandler:
    """异常值处理器：检测并处理异常值."""

    def __init__(
        self,
        detection_method: str = "sigma3",
        handling_strategy: str = "separate",
    ):
        """初始化处理器.

        Args:
            detection_method: 检测方法
            handling_strategy: 处理策略
                - "separate": 分离存储，高精度保留
                - "clip": 截断到阈值
                - "smooth": 平滑处理
        """
        self.detector = OutlierDetector(method=detection_method)
        self.strategy = handling_strategy

    def process(self, activation, bits: int = 4) -> tuple:
        """处理激活值中的异常值.

        Returns:
            (processed_activation, outlier_metadata)
        """
        outliers = self.detector.detect(activation)

        if self.strategy == "separate":
            return self._handle_separate(activation, outliers, bits)
        elif self.strategy == "clip":
            return self._handle_clip(activation, outliers)
        elif self.strategy == "smooth":
            return self._handle_smooth(activation, outliers)
        else:
            return activation, {"outliers": outliers.to_dict()}

    def _handle_separate(self, activation, outliers: OutlierGroup, bits: int) -> tuple:
        """分离存储：异常值用高精度单独存储."""
        try:
            import numpy as np
        except ImportError:
            return activation, {"outliers": outliers.to_dict()}

        if isinstance(activation, list):
            activation = np.array(activation)

        # 创建正常值和异常值的副本
        normal_activation = activation.copy()
        high_precision_outliers = {}

        # 将异常值位置置零，单独保存
        for idx, val in zip(outliers.indices, outliers.values):
            normal_activation[idx] = 0
            high_precision_outliers[idx] = val

        return normal_activation, {
            "outliers": outliers.to_dict(),
            "high_precision_values": high_precision_outliers,
            "strategy": "separate",
            "bits": bits,
        }

    def _handle_clip(self, activation, outliers: OutlierGroup) -> tuple:
        """截断处理：将异常值截断到阈值."""
        try:
            import numpy as np
        except ImportError:
            return activation, {"outliers": outliers.to_dict()}

        if isinstance(activation, list):
            activation = np.array(activation)

        # 计算 3-sigma 边界
        mean = np.mean(activation)
        std = np.std(activation)
        lower = mean - 3 * std
        upper = mean + 3 * std

        clipped = np.clip(activation, lower, upper)

        return clipped, {
            "outliers": outliers.to_dict(),
            "strategy": "clip",
            "clip_bounds": (float(lower), float(upper)),
        }

    def _handle_smooth(self, activation, outliers: OutlierGroup) -> tuple:
        """平滑处理：用邻近值的平均替代异常值."""
        try:
            import numpy as np
        except ImportError:
            return activation, {"outliers": outliers.to_dict()}

        if isinstance(activation, list):
            activation = np.array(activation)

        smoothed = activation.copy()

        # 用相邻值的平均替代
        for idx in outliers.indices:
            if idx > 0 and idx < len(activation) - 1:
                # 用前后值的平均
                smoothed[idx] = (activation[idx - 1] + activation[idx + 1]) / 2
            elif idx > 0:
                smoothed[idx] = activation[idx - 1]
            elif idx < len(activation) - 1:
                smoothed[idx] = activation[idx + 1]

        return smoothed, {
            "outliers": outliers.to_dict(),
            "strategy": "smooth",
        }
