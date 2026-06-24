"""漂移检测增强模块 — 支持多种检测方法."""

from __future__ import annotations

import logging
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, entropy

logger = logging.getLogger(__name__)


class DriftDetector:
    """漂移检测器 — 支持多种方法."""

    def __init__(self, method: str = "l1", threshold: float = 0.1):
        self.method = method
        self.threshold = threshold
        self.reference = None

    def update_reference(self, data: np.ndarray) -> None:
        """更新基准分布"""
        self.reference = data

    def detect(self, data: np.ndarray) -> tuple[bool, float]:
        """检测漂移

        Returns:
            (是否漂移, 漂移分数)
        """
        if self.reference is None:
            self.update_reference(data)
            return False, 0.0

        if self.method == "l1":
            return self._l1_distance(self.reference, data)
        elif self.method == "js":
            return self._js_divergence(self.reference, data)
        elif self.method == "ks":
            return self._ks_test(self.reference, data)
        elif self.method == "kl":
            return self._kl_divergence(self.reference, data)
        elif self.method == "wasserstein":
            return self._wasserstein(self.reference, data)
        else:
            logger.warning(f"Unknown method: {self.method}")
            return False, 0.0

    def _l1_distance(self, ref: np.ndarray, cur: np.ndarray) -> tuple[bool, float]:
        """L1 距离（曼哈顿距离）"""
        # 对于分布字典
        if isinstance(ref, dict) and isinstance(cur, dict):
            all_keys = set(ref.keys()) | set(cur.keys())
            distance = sum(abs(ref.get(k, 0) - cur.get(k, 0)) for k in all_keys)
            # 归一化到 [0, 1]
            max_distance = sum(abs(ref.get(k, 0)) + abs(cur.get(k, 0)) for k in all_keys)
            if max_distance > 0:
                distance /= max_distance
            return distance > self.threshold, distance

        # 对于数组
        ref_norm = ref / np.sum(np.abs(ref)) if np.sum(np.abs(ref)) > 0 else ref
        cur_norm = cur / np.sum(np.abs(cur)) if np.sum(np.abs(cur)) > 0 else cur
        distance = np.sum(np.abs(ref_norm - cur_norm))
        return distance > self.threshold, distance

    def _js_divergence(self, ref: np.ndarray, cur: np.ndarray) -> tuple[bool, float]:
        """JS 散度"""
        # 构建直方图
        ref_hist, _ = np.histogram(ref, bins=50, density=True)
        cur_hist, _ = np.histogram(cur, bins=50, density=True)

        # 加小值避免 log(0)
        ref_hist += 1e-10
        cur_hist += 1e-10

        js_div = jensenshannon(ref_hist, cur_hist)
        return js_div > self.threshold, js_div

    def _ks_test(self, ref: np.ndarray, cur: np.ndarray) -> tuple[bool, float]:
        """KS 检验"""
        statistic, p_value = ks_2samp(ref, cur)
        # p_value < 0.05 表示有显著差异
        return p_value < 0.05, (1 - p_value)  # 返回置信度

    def _kl_divergence(self, ref: np.ndarray, cur: np.ndarray) -> tuple[bool, float]:
        """KL 散度"""
        ref_hist, _ = np.histogram(ref, bins=50, density=True)
        cur_hist, _ = np.histogram(cur, bins=50, density=True)

        ref_hist += 1e-10
        cur_hist += 1e-10

        kl_div = entropy(ref_hist, cur_hist)
        return kl_div > self.threshold, kl_div

    def _wasserstein(self, ref: np.ndarray, cur: np.ndarray) -> tuple[bool, float]:
        """Wasserstein 距离"""
        from scipy.stats import wasserstein_distance

        distance = wasserstein_distance(ref, cur)
        # 需要根据数据范围调整阈值
        return distance > self.threshold, distance


class EWMADriftDetector:
    """指数加权移动平均漂移检测 — 实时监控"""

    def __init__(self, alpha: float = 0.1, threshold: float = 3.0):
        self.alpha = alpha          # 平滑系数
        self.threshold = threshold   # 控制限倍数
        self.mean = None
        self.var = None

    def update(self, value: float) -> tuple[bool, dict]:
        """更新检测器

        Returns:
            (是否漂移, 统计信息)
        """
        if self.mean is None:
            self.mean = value
            self.var = 0
            return False, {"mean": self.mean, "std": 0}

        # 更新均值
        old_mean = self.mean
        self.mean = self.alpha * value + (1 - self.alpha) * self.mean

        # 更新方差
        self.var = (1 - self.alpha) * (self.var + self.alpha * (value - old_mean) ** 2)

        # 计算控制限
        std = np.sqrt(self.var)
        upper = self.mean + self.threshold * std
        lower = self.mean - self.threshold * std

        drifted = (value > upper) or (value < lower)

        stats = {
            "mean": self.mean,
            "std": std,
            "upper": upper,
            "lower": lower,
            "value": value,
        }

        return drifted, stats


class WindowDriftDetector:
    """滑动窗口漂移检测 — 批量监控"""

    def __init__(self, window_size: int = 1000, detector: DriftDetector = None):
        self.window_size = window_size
        self.buffer = []
        self.detector = detector or DriftDetector(method="js", threshold=0.1)

    def add_sample(self, value) -> tuple[bool, float]:
        """添加样本

        Returns:
            (是否漂移, 漂移分数)
        """
        self.buffer.append(value)

        if len(self.buffer) >= self.window_size:
            if self.detector.reference is None:
                # 第一次：建立基准
                self.detector.update_reference(np.array(self.buffer))
                self.buffer = []
                return False, 0.0
            else:
                # 检测漂移
                drifted, score = self.detector.detect(np.array(self.buffer))
                if drifted:
                    # 漂移：更新基准
                    self.detector.update_reference(np.array(self.buffer))
                self.buffer = []
                return drifted, score

        return False, 0.0


# 使用示例
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # 模拟数据漂移
    np.random.seed(42)
    # 前 1000 个样本：N(0, 1)
    # 后 1000 个样本：N(1, 1) — 漂移！
    data = np.concatenate([np.random.normal(0, 1, 1000), np.random.normal(1, 1, 1000)])

    # 测试不同方法
    methods = ["l1", "js", "ks"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for i, method in enumerate(methods):
        detector = DriftDetector(method=method, threshold=0.1)
        window_size = 200
        scores = []

        for j in range(0, len(data), window_size):
            window = data[j:j+window_size]
            if detector.reference is None:
                detector.update_reference(window)
                scores.append(0)
            else:
                _, score = detector.detect(window)
                scores.append(score)

        axes[i].plot(scores)
        axes[i].axvline(x=1000//window_size, color='r', linestyle='--', label='Drift Point')
        axes[i].set_title(f"{method.upper()} Drift Score")
        axes[i].set_xlabel("Window")
        axes[i].set_ylabel("Drift Score")
        axes[i].legend()
        axes[i].grid(True)

    plt.tight_layout()
    plt.savefig("drift_detection_demo.png", dpi=150)
    print("Saved drift detection demo to drift_detection_demo.png")
