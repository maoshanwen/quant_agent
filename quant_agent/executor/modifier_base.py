"""QuantModifier 基类 — 参考 llm-compressor Modifier 生命周期.

每个量化方法 (GPTQ, AWQ, RTN, ...) 实现为一个 QuantModifier 子类,
通过 ModifierRegistry 自动发现和注册。

生命周期:
  1. initialize(model, config) — 加载模型, 准备资源
  2. quantize(model_path, calib_data, layer_specs, output_dir) — 执行量化
  3. finalize(output_dir) — 保存, 清理资源
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.types import ModifierConfig, LayerQuantSpec


class QuantModifier(ABC):
    """量化方法基类."""

    name: str = ""
    requires_calibration: bool = False
    requires_gpu: bool = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.name:
            from .modifier_registry import ModifierRegistry
            ModifierRegistry.register(cls.name, cls)

    @abstractmethod
    def initialize(self, model_path: str, config: ModifierConfig) -> None:
        """准备量化所需资源 (加载 tokenizer 等)."""

    @abstractmethod
    def quantize(
        self,
        model_path: str,
        layer_specs: list[LayerQuantSpec],
        calib_data_dir: str,
        output_dir: str,
    ) -> str:
        """执行量化, 返回输出目录."""

    def finalize(self, output_dir: str) -> None:
        """清理资源 (可选覆盖)."""
