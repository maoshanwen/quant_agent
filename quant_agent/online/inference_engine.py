"""InferenceEngine — 在线推理引擎.

M3+ 阶段实现。管理量化模型的加载和推理请求处理。
"""

from __future__ import annotations


class InferenceEngine:
    """推理引擎 (M3+ stub)."""

    def load_model(self, model_path: str) -> None:
        raise NotImplementedError("InferenceEngine is M3+ feature")

    def infer(self, inputs: list[str]) -> list[str]:
        raise NotImplementedError("InferenceEngine is M3+ feature")
