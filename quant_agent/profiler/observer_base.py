"""Observer 基类 — 统一敏感度统计收集.

参考 llm-compressor 的 Observer 模式:
- 每个 Observer 负责一种统计 (min/max, magnitude, outlier, etc.)
- 通过 PyTorch forward hook 在线收集
- @Observer.register 装饰器自动注册到工厂
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class Observer(ABC):
    """统计观测器基类."""

    name: str = ""
    requires_calibration: bool = True

    _registry: ClassVar[dict[str, type[Observer]]] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(subcls):
            cls._registry[name] = subcls
            subcls.name = name
            return subcls
        return decorator

    @classmethod
    def create(cls, name: str, **kwargs) -> Observer:
        if name not in cls._registry:
            raise ValueError(f"Unknown observer: {name}. Available: {list(cls._registry)}")
        return cls._registry[name](**kwargs)

    @classmethod
    def available(cls) -> list[str]:
        return list(cls._registry.keys())

    @abstractmethod
    def update(self, observed: torch.Tensor, module_name: str = "") -> None:
        """用新观测值更新统计."""

    @abstractmethod
    def get_statistics(self) -> dict[str, float | list[float]]:
        """返回收集到的统计量."""

    def reset(self) -> None:
        """重置内部状态."""
