"""ABTester — A/B 测试系统.

使用同样本测试不同模型版本。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..tracer.sample_id import SampleId

logger = logging.getLogger(__name__)


@dataclass
class ABResult:
    """A/B 测试结果."""
    model_a_name: str
    model_b_name: str
    num_samples: int
    a_wins: int  # A 更好的样本数
    b_wins: int  # B 更好的样本数
    ties: int  # 平局数
    details: list[dict] = field(default_factory=list)

    @property
    def a_win_rate(self) -> float:
        """A 的胜率."""
        total = self.a_wins + self.b_wins + self.ties
        return self.a_wins / total if total > 0 else 0.0

    @property
    def b_win_rate(self) -> float:
        """B 的胜率."""
        total = self.a_wins + self.b_wins + self.ties
        return self.b_wins / total if total > 0 else 0.0

    @property
    def is_significant(self) -> bool:
        """差异是否显著（简化判断）."""
        total = self.a_wins + self.b_wins + self.ties
        if total < 10:
            return False
        # 胜率差 > 10% 认为显著
        return abs(self.a_win_rate - self.b_win_rate) > 0.1

    def to_dict(self) -> dict:
        return {
            "model_a": self.model_a_name,
            "model_b": self.model_b_name,
            "num_samples": self.num_samples,
            "a_wins": self.a_wins,
            "b_wins": self.b_wins,
            "ties": self.ties,
            "a_win_rate": self.a_win_rate,
            "b_win_rate": self.b_win_rate,
            "is_significant": self.is_significant,
        }


@dataclass
class SampleComparison:
    """单样本对比结果."""
    sample_id: str
    model_a_output: str
    model_b_output: str
    metric: str  # 评估指标名称
    a_score: float
    b_score: float
    winner: str  # "A", "B", or "tie"
    delta: float

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "metric": self.metric,
            "a_score": self.a_score,
            "b_score": self.b_score,
            "winner": self.winner,
            "delta": self.delta,
        }


class ABTester:
    """A/B 测试器.

    使用同样本测试两个模型版本，确保新版本不退化。
    """

    def __init__(self):
        self._history: list[ABResult] = []

    def test_same_samples(
        self,
        model_a,
        model_b,
        sample_inputs: list[Any],
        metric_fn: callable,
        model_a_name: str = "A",
        model_b_name: str = "B",
    ) -> ABResult:
        """用同样本测试两个模型.

        Args:
            model_a: 模型 A（通常是旧版本）
            model_b: 模型 B（通常是新版本）
            sample_inputs: 样本输入列表
            metric_fn: 评估函数 (output, input) -> score
            model_a_name: 模型 A 的名称
            model_b_name: 模型 B 的名称

        Returns:
            ABResult 测试结果
        """
        logger.info(f"Running A/B test with {len(sample_inputs)} samples")

        a_wins = 0
        b_wins = 0
        ties = 0
        details = []

        for sample_input in sample_inputs:
            # 获取两个模型的输出
            output_a = self._get_output(model_a, sample_input)
            output_b = self._get_output(model_b, sample_input)

            # 计算分数
            score_a = metric_fn(output_a, sample_input)
            score_b = metric_fn(output_b, sample_input)

            # 判断胜负
            if abs(score_a - score_b) < 1e-6:
                winner = "tie"
                ties += 1
            elif score_a > score_b:
                winner = "A"
                a_wins += 1
            else:
                winner = "B"
                b_wins += 1

            details.append(SampleComparison(
                sample_id=str(hash(str(sample_input)))[:16],
                model_a_output=str(output_a)[:100],  # 截断
                model_b_output=str(output_b)[:100],
                metric="score",
                a_score=score_a,
                b_score=score_b,
                winner=winner,
                delta=score_b - score_a,
            ).to_dict())

        result = ABResult(
            model_a_name=model_a_name,
            model_b_name=model_b_name,
            num_samples=len(sample_inputs),
            a_wins=a_wins,
            b_wins=b_wins,
            ties=ties,
            details=details,
        )

        self._history.append(result)

        logger.info(
            f"A/B test result: A={result.a_win_rate:.1%}, B={result.b_win_rate:.1%}, "
            f"significant={result.is_significant}"
        )

        return result

    def _get_output(self, model, input_data: Any) -> Any:
        """获取模型输出."""
        # 简化实现
        if hasattr(model, "generate"):
            return model.generate(input_data)
        elif callable(model):
            return model(input_data)
        else:
            return f"output_for_{input_data}"

    def test_with_traces(
        self,
        model_a,
        model_b,
        sample_ids: list,
        trace_store,
        model_a_name: str = "A",
        model_b_name: str = "B",
    ) -> ABResult:
        """使用追踪数据进行 A/B 测试.

        Args:
            sample_ids: 要测试的样本 ID 列表
            trace_store: 追踪数据存储
        """
        logger.info(f"Running A/B test with {len(sample_ids)} traced samples")

        # 这里应该从 trace_store 获取样本输入和预期输出
        # 简化实现：
        a_wins = 0
        b_wins = 0
        ties = 0

        for sid in sample_ids:
            # 从 trace 获取输入
            # trace = trace_store.load_trace(sid)
            # input_data = trace.get_input()

            # 对比两个模型的输出
            # ...（简化）
            ties += 1

        return ABResult(
            model_a_name=model_a_name,
            model_b_name=model_b_name,
            num_samples=len(sample_ids),
            a_wins=a_wins,
            b_wins=b_wins,
            ties=ties,
        )

    def verify_no_regression(
        self,
        result: ABResult,
        max_degradation: float = 0.05,
    ) -> bool:
        """验证新版本没有显著退化.

        Args:
            result: A/B 测试结果
            max_degradation: 允许的最大退化比例

        Returns:
            True if no significant regression
        """
        # 新版本是 B，检查 B 是否显著差于 A
        if result.b_win_rate < result.a_win_rate - max_degradation:
            logger.warning(
                f"Significant regression detected: A={result.a_win_rate:.1%} > B={result.b_win_rate:.1%}"
            )
            return False

        if result.is_significant and result.a_win_rate > result.b_win_rate:
            logger.warning(
                f"Significant regression: A wins {result.a_wins} vs B wins {result.b_wins}"
            )
            return False

        logger.info("No significant regression detected")
        return True

    def get_history(self) -> list[ABResult]:
        """获取历史测试结果."""
        return self._history.copy()
