"""KernelBench — per-shape weight-only 内核微基准.

针对模型中每个 Linear 的实际 (M, N, K, bits, group) 在目标硬件上
跑一遍, 把延迟存成 LUT (JSON), 供 ``perf_predict`` 修正"weight 加
载时间"这一项的解析估算 — 这就是 ARCHITECTURE 里说的"硬件感知"
反馈环里缺失的微观层。

设计原则:
- CUDA 上若安装了 ``awq`` (AutoAWQ) 或 ``marlin`` 就调真实 kernel
- 否则退化为解析估算 (与 ``perf_predict.predict_decode`` 同公式),
  仍然保留 LUT 结构, 这样上层逻辑不依赖于具体硬件
- Mac / CI 上不需要 GPU 也能跑出"虚拟 LUT", 方便单测
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from ..config.schema import HardwareConfig
from ..executor.kernel_backend import (
    KernelBackendRegistry,
    KernelDescriptor,
    select_kernel,
)

logger = logging.getLogger(__name__)

__all__ = ["KernelBenchEntry", "KernelBench"]


@dataclass
class KernelBenchEntry:
    """单条基准记录."""

    M: int
    N: int
    K: int
    bits: int
    group_size: int
    backend: str
    latency_ms: float
    bytes_per_step: int = 0
    platform: str = ""
    measured: bool = False    # True = 真实 kernel 实测, False = 解析估算

    def key(self) -> str:
        return f"{self.backend}|{self.M}x{self.N}x{self.K}|b{self.bits}|g{self.group_size}"


@dataclass
class KernelBenchLUT:
    """LUT 持久化结构."""

    platform: str = ""
    entries: dict[str, KernelBenchEntry] = field(default_factory=dict)

    def add(self, entry: KernelBenchEntry) -> None:
        self.entries[entry.key()] = entry

    def lookup(
        self,
        *,
        backend: str,
        M: int,
        N: int,
        K: int,
        bits: int,
        group_size: int,
    ) -> Optional[KernelBenchEntry]:
        e = KernelBenchEntry(M, N, K, bits, group_size, backend, 0.0)
        return self.entries.get(e.key())

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "platform": self.platform,
            "entries": [asdict(e) for e in self.entries.values()],
        }
        p.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "KernelBenchLUT":
        p = Path(path)
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text())
        lut = cls(platform=raw.get("platform", ""))
        for item in raw.get("entries", []):
            e = KernelBenchEntry(**item)
            lut.entries[e.key()] = e
        return lut


class KernelBench:
    """权重-only 内核微基准器."""

    def __init__(self, hardware: HardwareConfig) -> None:
        self.hardware = hardware

    # ------------------------------------------------------------
    # 公共入口
    # ------------------------------------------------------------

    def bench_linear(
        self,
        *,
        M: int,
        N: int,
        K: int,
        bits: int = 4,
        group_size: int = 128,
        backend: Optional[str] = None,
        warmup: int = 2,
        rounds: int = 10,
    ) -> KernelBenchEntry:
        """对单个 (M, N, K) Linear 跑一遍微基准.

        ``backend=None`` 时会调 ``select_kernel`` 自动选最合适的后端。
        """
        if backend is None:
            sel = select_kernel(
                bits=bits,
                group_size=group_size,
                hardware=self.hardware,
                batch=M,
            )
            if sel.recommended is None:
                raise RuntimeError("No usable kernel backend found.")
            desc = sel.recommended
        else:
            desc = KernelBackendRegistry.get(backend)

        # 真实 kernel 路径
        if self.hardware.target_platform == "nvidia_cuda":
            real = self._try_bench_cuda(desc, M, N, K, bits, group_size, warmup, rounds)
            if real is not None:
                return real

        # 解析估算 fallback
        return self._analytic_bench(desc, M, N, K, bits, group_size)

    def sweep_model(
        self,
        *,
        shapes: list[tuple[int, int, int]],     # [(M, N, K), ...]
        bits: int = 4,
        group_size: int = 128,
        backend: Optional[str] = None,
    ) -> KernelBenchLUT:
        """扫一组形状, 返回 LUT."""
        lut = KernelBenchLUT(platform=self.hardware.target_platform)
        for (M, N, K) in shapes:
            entry = self.bench_linear(
                M=M, N=N, K=K, bits=bits, group_size=group_size, backend=backend,
            )
            lut.add(entry)
        return lut

    def sweep_for_plan(
        self,
        *,
        arch,                                   # ModelArchConfig
        plan,                                   # QuantPlan
        batch_sizes: Optional[list[int]] = None,
        backend: Optional[str] = None,
        existing_lut: Optional[KernelBenchLUT] = None,
    ) -> KernelBenchLUT:
        """根据模型架构 + 当前量化计划自动派生 (M, N, K, bits, group) 组合并扫描.

        会自动扫描:
          - 4 类 Linear shape: q/o (hidden, hidden), kv (n_kv, hidden),
            ffn-in (ffn, hidden), ffn-out (hidden, ffn)
          - 计划中所有 (weight_bits, group_size) 组合
          - batch_sizes 默认 [1, max_batch_size] (去重)

        ``existing_lut`` 不为 None 时, 已有的 key 不会重跑, 实现增量缓存。
        """
        hidden = arch.hidden_size
        n_kv = arch.num_kv_heads * arch.head_dim
        ffn = arch.intermediate_size
        shape_set = {
            (hidden, hidden), (n_kv, hidden),
            (ffn, hidden), (hidden, ffn),
        }
        if batch_sizes is None:
            batch_sizes = sorted({1, max(self.hardware.max_batch_size, 1)})

        combos = {(s.weight_bits, s.group_size) for s in plan.layers}
        if not combos:
            combos = {(4, 128)}

        lut = existing_lut or KernelBenchLUT(platform=self.hardware.target_platform)
        for bits, group in combos:
            for M in batch_sizes:
                for (N, K) in shape_set:
                    probe = KernelBenchEntry(
                        M=M, N=N, K=K, bits=bits, group_size=group,
                        backend=backend or "_auto", latency_ms=0.0,
                    )
                    # 增量: 命中既有任意 backend 的同形状条目就跳过
                    if any(
                        (e.M, e.N, e.K, e.bits, e.group_size) ==
                        (M, N, K, bits, group)
                        for e in lut.entries.values()
                    ):
                        continue
                    entry = self.bench_linear(
                        M=M, N=N, K=K, bits=bits, group_size=group,
                        backend=backend,
                    )
                    lut.add(entry)
                    _ = probe  # silence linter
        return lut

    # ------------------------------------------------------------
    # 真实 CUDA kernel 实测 (软依赖)
    # ------------------------------------------------------------

    def _try_bench_cuda(
        self,
        desc: KernelDescriptor,
        M: int, N: int, K: int,
        bits: int, group_size: int,
        warmup: int, rounds: int,
    ) -> Optional[KernelBenchEntry]:
        """尝试用 AutoAWQ / Marlin 跑真实 kernel; 失败返回 None."""
        try:
            import torch
        except ImportError:
            return None
        if not torch.cuda.is_available():
            return None

        try:
            if desc.name in ("autoawq_gemm", "autoawq_gemv"):
                return self._bench_autoawq(desc, M, N, K, group_size, warmup, rounds)
            if desc.name in ("marlin", "marlin_24_sparse"):
                return self._bench_marlin(desc, M, N, K, warmup, rounds)
        except Exception as e:
            logger.debug(f"Real kernel bench for {desc.name} failed: {e}")
        return None

    def _bench_autoawq(self, desc, M, N, K, group_size, warmup, rounds):
        try:
            import torch
            from awq.modules.linear.gemm import WQLinear_GEMM
            from awq.modules.linear.gemv import WQLinear_GEMV
        except ImportError:
            return None

        cls = WQLinear_GEMV if desc.name == "autoawq_gemv" else WQLinear_GEMM
        layer = cls(
            w_bit=4, group_size=group_size,
            in_features=K, out_features=N, bias=False,
            dev=torch.device("cuda"),
        )
        x = torch.randn(M, K, dtype=torch.float16, device="cuda")

        for _ in range(warmup):
            _ = layer(x)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(rounds):
            _ = layer(x)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000 / rounds

        return KernelBenchEntry(
            M=M, N=N, K=K, bits=4, group_size=group_size,
            backend=desc.name, latency_ms=latency_ms,
            bytes_per_step=N * K // 2,
            platform="nvidia_cuda", measured=True,
        )

    def _bench_marlin(self, desc, M, N, K, warmup, rounds):
        try:
            import torch
            import marlin
        except ImportError:
            return None

        # Marlin requires N % 128 == 0, K % 128 == 0
        if N % 128 != 0 or K % 128 != 0:
            return None

        layer = marlin.Layer(in_features=K, out_features=N, groupsize=128)
        layer.B = torch.randint(
            -(2**31), 2**31 - 1, (K // 16, N * 16 // 8),
            dtype=torch.int32, device="cuda",
        )
        layer.s = torch.randn(K // 128, N, dtype=torch.float16, device="cuda")
        x = torch.randn(M, K, dtype=torch.float16, device="cuda")
        workspace = torch.zeros(N // 128 * 16, dtype=torch.int32, device="cuda")

        for _ in range(warmup):
            _ = layer(x, workspace=workspace)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(rounds):
            _ = layer(x, workspace=workspace)
        torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000 / rounds

        return KernelBenchEntry(
            M=M, N=N, K=K, bits=4, group_size=128,
            backend=desc.name, latency_ms=latency_ms,
            bytes_per_step=N * K // 2,
            platform="nvidia_cuda", measured=True,
        )

    # ------------------------------------------------------------
    # 解析估算 fallback (无 GPU 也能跑)
    # ------------------------------------------------------------

    def _analytic_bench(
        self,
        desc: KernelDescriptor,
        M: int, N: int, K: int, bits: int, group_size: int,
    ) -> KernelBenchEntry:
        """与 ``perf_predict`` 同公式: 取 memory-bound vs compute-bound 的较大者."""
        bytes_per_weight = bits / 8.0
        weight_bytes = N * K * bytes_per_weight

        # group scales / zeros 额外字节 (per-group 16-bit scale + ~4-bit zero)
        if group_size > 0:
            scale_bytes = (N * K // group_size) * 2
            if not desc.features.zero_point_prefused:
                scale_bytes += (N * K // group_size)
        else:
            scale_bytes = N * 2

        total_bytes = weight_bytes + scale_bytes + (M * K * 2)  # FP16 激活

        bw_gbs = self.hardware.memory_bandwidth_gbs or 200.0
        mem_ms = total_bytes / (bw_gbs * 1e9) * 1000

        flops = 2.0 * M * N * K
        compute_tflops = self.hardware.compute_flops_tflops or 20.0
        compute_ms = flops / (compute_tflops * 1e12) * 1000

        # 融合特性给一个经验加速 (匹配 sweet spot 的内核拿到更高 utilization)
        score = desc.score_for_batch(M)
        eff_compute = compute_ms / max(0.4, score)

        latency_ms = max(mem_ms, eff_compute)
        return KernelBenchEntry(
            M=M, N=N, K=K, bits=bits, group_size=group_size,
            backend=desc.name, latency_ms=latency_ms,
            bytes_per_step=int(total_bytes),
            platform=self.hardware.target_platform, measured=False,
        )
