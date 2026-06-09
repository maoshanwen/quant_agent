"""YAML 配置加载与校验."""

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import get_type_hints, Union

import yaml

from .hardware_detect import autodetect
from .schema import (
    AgentConfig, HardwareConfig, ModelArchConfig, QuantSearchSpace,
    EvalConfig, GovernorThresholds, TriggerConfig,
)


def _apply_dict_to_dataclass(dc_class, data: dict):
    """递归地将 dict 应用到 dataclass，忽略未知字段."""
    if not isinstance(data, dict):
        return data

    hints = get_type_hints(dc_class)
    kwargs = {}
    for f in fields(dc_class):
        if f.name not in data:
            continue
        val = data[f.name]
        ft = hints.get(f.name)
        if ft is not None and isinstance(ft, type) and is_dataclass(ft) and isinstance(val, dict):
            kwargs[f.name] = _apply_dict_to_dataclass(ft, val)
        else:
            kwargs[f.name] = val
    return dc_class(**kwargs)


def load_config(path: Union[str, Path]) -> AgentConfig:
    """从 YAML 文件加载 AgentConfig."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = _apply_dict_to_dataclass(AgentConfig, raw)

    # ---- 自动补全 ----
    # 1. 硬件参数 (平台 / compute capability / 显存 / TFLOPS / 带宽)
    autodetect(cfg.hardware)

    # 2. KernelBench LUT 默认放到 registry_dir, 不需要用户手填
    if not cfg.hardware.kernel_lut_path:
        cfg.hardware.kernel_lut_path = str(
            Path(cfg.registry_dir) / f"kernel_lut_{cfg.hardware.target_platform}.json"
        )

    return cfg


def save_default_config(path: Union[str, Path]) -> None:
    """将默认配置写入 YAML 文件（用于生成模板）."""
    import dataclasses

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = AgentConfig()
    data = dataclasses.asdict(cfg)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
