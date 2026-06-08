"""ModifierRegistry — 参考 llm-compressor ModifierFactory 的自动发现注册表.

使用 pkgutil.walk_packages 扫描 executor.modifiers 包下的所有模块,
自动收集继承自 QuantModifier 的子类。
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import Optional

from .modifier_base import QuantModifier

logger = logging.getLogger(__name__)

__all__ = ["ModifierRegistry"]

_MODIFIERS_PACKAGE = "quant_agent.executor.modifiers"


class ModifierRegistry:
    """量化方法注册表."""

    _registry: dict[str, type[QuantModifier]] = {}
    _discovered: bool = False

    @classmethod
    def register(cls, name: str, modifier_cls: type[QuantModifier]) -> None:
        if name in cls._registry:
            return
        cls._registry[name] = modifier_cls
        logger.debug(f"Registered modifier: {name} -> {modifier_cls.__name__}")

    @classmethod
    def discover(cls) -> None:
        """扫描 executor.modifiers 包, 触发所有 QuantModifier 子类的自注册."""
        if cls._discovered:
            return
        try:
            package = importlib.import_module(_MODIFIERS_PACKAGE)
        except ImportError:
            logger.warning(f"Package {_MODIFIERS_PACKAGE} not found")
            cls._discovered = True
            return

        for _importer, modname, _is_pkg in pkgutil.walk_packages(
            package.__path__, _MODIFIERS_PACKAGE + "."
        ):
            try:
                importlib.import_module(modname)
            except Exception as e:
                logger.warning(f"Failed to import modifier module {modname}: {e}")

        cls._discovered = True
        logger.info(f"Discovered modifiers: {list(cls._registry.keys())}")

    @classmethod
    def get(cls, name: str) -> type[QuantModifier]:
        """获取指定名称的 Modifier 类."""
        if not cls._discovered:
            cls.discover()
        if name not in cls._registry:
            raise ValueError(
                f"Unknown modifier: '{name}'. "
                f"Available: {list(cls._registry.keys())}"
            )
        return cls._registry[name]

    @classmethod
    def create(cls, name: str, **kwargs) -> QuantModifier:
        """创建 Modifier 实例."""
        modifier_cls = cls.get(name)
        return modifier_cls(**kwargs)

    @classmethod
    def available(cls) -> list[str]:
        if not cls._discovered:
            cls.discover()
        return list(cls._registry.keys())
