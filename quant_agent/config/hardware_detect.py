"""硬件自动探测 — 把 HardwareConfig 里那些"手动填的"字段填好.

调用 ``autodetect(hardware)`` 会在 *未显式设置* 的字段上原地补值:

- ``target_platform``     : 根据 torch.cuda / mps 自动选 nvidia_cuda / mac_metal
- ``compute_capability``  : torch.cuda.get_device_capability(0) → "8.7" 等
- ``peak_memory_gb``      : torch.cuda.get_device_properties(0).total_memory
- ``compute_flops_tflops``: 由 device name 查内置 DB
- ``memory_bandwidth_gbs``: 由 device name 查内置 DB

显式在 YAML 里写过的字段不会被覆盖 (用 ``None`` / 默认值判定).
"""

from __future__ import annotations

import logging
import platform
from typing import Optional

from .schema import HardwareConfig

logger = logging.getLogger(__name__)

__all__ = ["autodetect", "detect_compute_capability", "detect_platform"]


# ============================================================
# 设备名 -> (TFLOPS FP16, 带宽 GB/s) 简表
# 数据来自各厂商公开 spec sheet, 用于自动填 HardwareConfig
# ============================================================

# 关键字匹配 (case-insensitive substring)
_DEVICE_DB: list[tuple[str, float, float]] = [
    # ---- NVIDIA Jetson ----
    ("orin nx",          50.0,   102.0),
    ("orin nano",        20.0,   68.0),
    ("orin",            275.0,   204.8),   # AGX Orin 64GB
    # ---- NVIDIA datacenter ----
    ("h100",            756.0,   3350.0),
    ("a100",            312.0,   2039.0),
    ("a10g",             62.5,   600.0),
    ("a10",              62.5,   600.0),
    ("l40s",            362.0,   864.0),
    ("l40",             181.0,   864.0),
    ("l4",               60.0,   300.0),
    # ---- NVIDIA consumer ----
    ("4090",            330.0,   1008.0),
    ("4080",            195.0,   717.0),
    ("3090",             71.0,   936.0),
    ("3080",             59.5,   760.0),
    ("2080 ti",          26.9,   616.0),
    # ---- Apple Silicon (估算, GPU TFLOPS) ----
    ("m3 max",            14.0,  400.0),
    ("m3 pro",             7.0,  150.0),
    ("m3",                 4.0,  100.0),
    ("m2 max",            13.6,  400.0),
    ("m2 pro",             6.8,  200.0),
    ("m2 ultra",          27.2,  800.0),
    ("m2",                 3.6,  100.0),
    ("m1 max",            10.4,  400.0),
    ("m1 pro",             5.2,  200.0),
    ("m1 ultra",          21.0,  800.0),
    ("m1",                 2.6,   68.0),
]


def _lookup_device(name: str) -> Optional[tuple[float, float]]:
    n = name.lower()
    for key, tflops, bw in _DEVICE_DB:
        if key in n:
            return (tflops, bw)
    # 兜底: 任何未来的 Apple Silicon (M4 / M5 / ...) 给一个保守估算
    if "apple" in n and any(s in n for s in (" m", "-m")):
        return (4.5, 120.0)
    return None


# ============================================================
# 平台 / Compute Capability 探测
# ============================================================

def detect_platform() -> str:
    """优先返回 nvidia_cuda > mac_metal."""
    try:
        import torch
        if torch.cuda.is_available():
            return "nvidia_cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mac_metal"
    except ImportError:
        pass
    if platform.system() == "Darwin":
        return "mac_metal"
    return "nvidia_cuda"


def detect_compute_capability() -> Optional[str]:
    """返回 e.g. '8.6' / '8.7'; 无 CUDA 时返回 None."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return f"{major}.{minor}"
    except Exception:
        return None


def _detect_device_name() -> Optional[str]:
    """优先 torch.cuda; 退回 platform.processor (Mac)."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    if platform.system() == "Darwin":
        # mac: 拿 chip 型号 (e.g. "Apple M2 Pro")
        try:
            import subprocess
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True, timeout=2,
            ).strip()
            return out or None
        except Exception:
            return platform.processor() or None
    return None


def _detect_peak_memory_gb() -> Optional[float]:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:
        pass
    # Mac: 统一内存
    try:
        import subprocess
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2)
        return float(out.strip()) / 1e9
    except Exception:
        return None


# ============================================================
# 主入口
# ============================================================

def autodetect(hardware: HardwareConfig) -> HardwareConfig:
    """在 *未设置* 的字段上原地补值."""
    # platform: 仅当用户保留默认 'mac_metal' 且实际是 CUDA 时才覆盖
    detected_plat = detect_platform()
    if hardware.target_platform in (None, "", "auto"):
        hardware.target_platform = detected_plat

    # compute capability
    if not hardware.compute_capability:
        cc = detect_compute_capability()
        if cc:
            hardware.compute_capability = cc

    # 设备 spec
    dev_name = _detect_device_name()
    if dev_name and (hardware.compute_flops_tflops is None or hardware.memory_bandwidth_gbs is None):
        spec = _lookup_device(dev_name)
        if spec:
            tflops, bw = spec
            if hardware.compute_flops_tflops is None:
                hardware.compute_flops_tflops = tflops
            if hardware.memory_bandwidth_gbs is None:
                hardware.memory_bandwidth_gbs = bw
            logger.info(f"Autodetected device '{dev_name}' -> {tflops} TFLOPS, {bw} GB/s")
        else:
            logger.info(f"Device '{dev_name}' not in DB; leaving flops/bandwidth unset.")

    # 总内存 — 仅当用户保留默认 16.0 (没改过) 时覆盖
    if hardware.peak_memory_gb in (None, 0, 16.0):
        mem = _detect_peak_memory_gb()
        if mem:
            hardware.peak_memory_gb = round(mem, 1)

    logger.info(
        f"Hardware autodetect: platform={hardware.target_platform} "
        f"cc={hardware.compute_capability} "
        f"peak_mem={hardware.peak_memory_gb}GB "
        f"flops={hardware.compute_flops_tflops}TF "
        f"bw={hardware.memory_bandwidth_gbs}GB/s"
    )
    return hardware
