"""硬件指标统一打印 — 关键节点的"快照报告".

对应文档里梳理过的三组硬件指标:
  1. 静态规格 (autodetect 填好的 HardwareConfig)
  2. 派生指标 (算力/带宽比、显存余量、roofline 上限)
  3. 动态能力 (KernelBench LUT 实测 + Eval/Bench 实测 MFU/MBU)

在 ``AgentLoop`` 的关键状态切换点 (boot / pre_quant / post_quant /
pre_publish / post_publish) 调一次相应方法, 就会把当前快照打到
``logger.info``, 方便在跑批量实验时 grep 关键指标的变化轨迹。

设计原则:
  - 完全 read-only, 不修改任何状态
  - 缺失字段一律打 "n/a", 不抛异常
  - 所有 banner 都以 ``[METRICS:<checkpoint>]`` 开头, 便于 grep
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from ..config.schema import HardwareConfig, ModelArchConfig
from ..core.types import (
    ArtifactRecord, BenchResult, EvalResult, QuantPlan, Verdict,
)

logger = logging.getLogger(__name__)


# ============================================================
# 派生指标 (无副作用的小工具)
# ============================================================

def _fmt(x: Optional[float], spec: str = ".2f", na: str = "n/a") -> str:
    if x is None:
        return na
    try:
        return format(x, spec)
    except (TypeError, ValueError):
        return na


def arithmetic_intensity_crossover(hardware: HardwareConfig) -> Optional[float]:
    """算力/带宽 交叉点 (ops/byte). FLOPS / BW 即 roofline 的 ridge point.

    业务含义: 模型每读 1 byte 权重至少要做这么多次 FP16 MAC, 才能跑满算力;
    低于该值就是 memory-bound, 此时低 bit 量化 + 高带宽利用率内核(MBU) 收益最大;
    高于该值是 compute-bound, 应该关注 MFU 与算子融合.
    """
    if not hardware.compute_flops_tflops or not hardware.memory_bandwidth_gbs:
        return None
    # TFLOPS / (GB/s) → (1e12 ops/s) / (1e9 bytes/s) = 1e3 ops/byte
    return hardware.compute_flops_tflops * 1000.0 / hardware.memory_bandwidth_gbs


def roofline_decode_tps_ceiling(
    arch: ModelArchConfig, hardware: HardwareConfig, avg_bits: float,
) -> Optional[float]:
    """单 batch decode 的带宽 roofline 上限 (tokens/s).

    decode 每步要把全部权重从 HBM 搬到 SM 一次, 上限 = BW / weight_bytes_per_token.
    """
    if not hardware.memory_bandwidth_gbs:
        return None
    # 每 token 权重读取量 ≈ active_params × (avg_bits/8) bytes
    h = arch.hidden_size
    ffn = arch.intermediate_size
    n_kv = arch.num_kv_heads * arch.head_dim
    per_layer_params = (
        2 * h * h          # q, o
        + 2 * h * n_kv     # k, v
        + 3 * h * ffn      # gate, up, down
    )
    total_params = per_layer_params * arch.num_layers
    bytes_per_token = total_params * (avg_bits / 8.0)
    bw_bytes_per_s = hardware.memory_bandwidth_gbs * 1e9
    return bw_bytes_per_s / bytes_per_token if bytes_per_token > 0 else None


def avg_bits_of_plan(plan: QuantPlan) -> float:
    if not plan.layers:
        return 16.0
    return sum(s.weight_bits for s in plan.layers) / len(plan.layers)


def avg_kv_bits_of_plan(plan: QuantPlan) -> float:
    if not plan.layers:
        return 16.0
    return sum(s.kv_bits for s in plan.layers) / len(plan.layers)


# ============================================================
# 主报告器
# ============================================================

class MetricsReporter:
    """五个固定检查点的打印器.

    用法 (在 AgentLoop 中):
        self.metrics = MetricsReporter(config.hardware)
        self.metrics.report_boot()                                  # 启动
        self.metrics.report_pre_quant(arch, plan, mem, perf)        # 量化前
        self.metrics.report_post_quant(arch, plan, artifact, lut)   # 量化后
        self.metrics.report_pre_publish(eval, bench, verdict)       # 发布前
        self.metrics.report_post_publish(artifact, decision)        # 发布后
    """

    def __init__(self, hardware: HardwareConfig) -> None:
        self.hardware = hardware

    # ---- 内部 banner 工具 ----

    @staticmethod
    def _banner(tag: str, title: str) -> None:
        line = "=" * 64
        logger.info(line)
        logger.info(f"[METRICS:{tag}] {title}")
        logger.info(line)

    @staticmethod
    def _kv(key: str, val) -> None:
        logger.info(f"  {key:<28s} {val}")

    # ---------------------------------------------------------
    # 1. 启动: 静态硬件规格 + 内核可用性
    # ---------------------------------------------------------

    def report_boot(self) -> None:
        from ..executor.kernel_backend import select_kernel

        hw = self.hardware
        self._banner("boot", "Hardware Spec (auto-detected)")
        self._kv("platform",         hw.target_platform)
        self._kv("compute_capability", hw.compute_capability or "n/a")
        self._kv("peak_memory_gb",   _fmt(hw.peak_memory_gb))
        self._kv("compute_flops_tflops", _fmt(hw.compute_flops_tflops, ".1f"))
        self._kv("memory_bandwidth_gbs", _fmt(hw.memory_bandwidth_gbs, ".1f"))

        # 多 GPU / 互联信息
        if hw.num_gpus and hw.num_gpus > 1:
            self._kv("num_gpus", hw.num_gpus)
            self._kv("nvlink_bandwidth_gbs", _fmt(hw.nvlink_bandwidth_gbs, ".1f"))
            self._kv("pcie_bandwidth_gbs", _fmt(hw.pcie_bandwidth_gbs, ".1f"))
        else:
            self._kv("num_gpus", "1 (single GPU)")

        ai = arithmetic_intensity_crossover(hw)
        self._kv("AI crossover (ops/byte)", _fmt(ai, ".1f"))
        self._kv("max_batch_size",   hw.max_batch_size)
        self._kv("target_seq_len",   hw.target_seq_len)
        self._kv("kernel_lut_path",  hw.kernel_lut_path or "n/a")

        # 自动挑一次默认的 W4G128 内核, 让用户启动时就看到挑了谁
        try:
            sel1 = select_kernel(bits=4, group_size=128, hardware=hw, batch=1)
            sel_b = select_kernel(
                bits=4, group_size=128, hardware=hw,
                batch=max(hw.max_batch_size, 1),
            )
            r1 = sel1.recommended.name if sel1.recommended else "none"
            rb = sel_b.recommended.name if sel_b.recommended else "none"
            self._kv("kernel @ W4G128 b=1", f"{r1} ({sel1.reason})")
            self._kv(
                f"kernel @ W4G128 b={hw.max_batch_size}",
                f"{rb} ({sel_b.reason})",
            )
            self._kv("kernel candidates",
                     ",".join(c.name for c in sel1.candidates) or "none")
        except Exception as e:  # pragma: no cover - defensive
            self._kv("kernel select error", str(e))
        logger.info("")

    # ---------------------------------------------------------
    # 2. 量化前: 计划 + 预测内存/吞吐 + roofline
    # ---------------------------------------------------------

    def report_pre_quant(
        self,
        arch: ModelArchConfig,
        plan: QuantPlan,
    ) -> None:
        from .memory_calc import compute_total_memory
        from .perf_predict import predict_prefill, predict_decode

        hw = self.hardware
        self._banner("pre_quant", "Plan & Predicted Hardware Footprint")
        self._kv("model",            arch.model_name_or_path or "n/a")
        self._kv("num_layers",       arch.num_layers)
        avg_w = avg_bits_of_plan(plan)
        avg_kv = avg_kv_bits_of_plan(plan)
        self._kv("avg weight bits",  _fmt(avg_w, ".2f"))
        self._kv("avg kv bits",      _fmt(avg_kv, ".2f"))
        # bits 分布直方图
        bit_hist: dict[int, int] = {}
        for s in plan.layers:
            bit_hist[s.weight_bits] = bit_hist.get(s.weight_bits, 0) + 1
        self._kv("weight bits hist", dict(sorted(bit_hist.items())))

        mem = compute_total_memory(arch, plan, hw)
        self._kv("predicted weight_gb",  _fmt(mem.weight_gb))
        self._kv("predicted kv_gb",      _fmt(mem.kv_cache_gb))
        self._kv("predicted activation_gb", _fmt(mem.activation_gb))
        self._kv("predicted total_gb",   _fmt(mem.total_gb))
        self._kv("budget_gb",            _fmt(mem.budget_gb))
        headroom = mem.budget_gb - mem.total_gb
        self._kv("headroom_gb",          _fmt(headroom))
        self._kv("within_budget",        mem.within_budget)

        try:
            pp = predict_prefill(arch, hw, plan)
            dp = predict_decode(arch, hw, plan)
            self._kv("predicted prefill tps", _fmt(pp.prefill_tok_per_s, ".1f"))
            self._kv("predicted decode tps",  _fmt(dp.decode_tps, ".1f"))
            self._kv("predicted decode tpot_ms", _fmt(dp.decode_tpot_ms, ".2f"))
            self._kv("predicted decode_max_batch", dp.decode_max_batch)
        except Exception as e:  # pragma: no cover
            self._kv("perf predict error", str(e))

        ceiling = roofline_decode_tps_ceiling(arch, hw, avg_w)
        self._kv("decode tps roofline",  _fmt(ceiling, ".1f"))
        if plan.predicted_tpot_ms > 0:
            self._kv("planner tpot_ms (LUT)", _fmt(plan.predicted_tpot_ms, ".2f"))
            self._kv("planner decode_tps (LUT)",
                     _fmt(plan.predicted_decode_tps, ".1f"))
        logger.info("")

    # ---------------------------------------------------------
    # 3. 量化后: artifact + LUT-aware 修正 + 文件大小
    # ---------------------------------------------------------

    def report_post_quant(
        self,
        arch: ModelArchConfig,
        plan: QuantPlan,
        artifact: ArtifactRecord,
    ) -> None:
        from .perf_predict import predict_decode, predict_decode_with_kernel_lut
        from .kernel_bench import KernelBenchLUT

        hw = self.hardware
        self._banner("post_quant", "Artifact & LUT-aware Refinement")
        self._kv("artifact_id",    artifact.artifact_id)
        self._kv("cluster_id",     artifact.cluster_id)
        self._kv("version",        artifact.version)
        self._kv("model_path",     artifact.model_path or "n/a")

        # 实际产物文件大小
        size_gb = _dir_size_gb(artifact.model_path)
        self._kv("on-disk size_gb", _fmt(size_gb))

        # LUT-aware decode 修正 (如果 LUT 文件存在)
        lut_path = hw.kernel_lut_path
        if lut_path and Path(lut_path).exists():
            try:
                lut = KernelBenchLUT.load(lut_path)
                base = predict_decode(arch, hw, plan)
                refined = predict_decode_with_kernel_lut(arch, hw, plan, lut)
                self._kv("lut entries",         len(lut.entries))
                self._kv("analytic tpot_ms",    _fmt(base.decode_tpot_ms, ".2f"))
                self._kv("LUT-aware tpot_ms",   _fmt(refined.decode_tpot_ms, ".2f"))
                self._kv("LUT-aware tps",       _fmt(refined.decode_tps, ".1f"))
                if base.decode_tpot_ms > 0:
                    delta = (
                        refined.decode_tpot_ms - base.decode_tpot_ms
                    ) / base.decode_tpot_ms * 100
                    self._kv("LUT correction %", _fmt(delta, "+.1f"))
            except Exception as e:  # pragma: no cover
                self._kv("LUT load error", str(e))
        else:
            self._kv("lut entries", "0 (no LUT yet)")
        logger.info("")

    # ---------------------------------------------------------
    # 4. 发布前: 评估 + 实测 bench + 闸门判决
    # ---------------------------------------------------------

    def report_pre_publish(
        self,
        eval_result: Optional[EvalResult],
        bench_result: Optional[BenchResult],
        verdict: Optional[Verdict],
    ) -> None:
        hw = self.hardware
        self._banner("pre_publish", "Eval & Bench Snapshot (gate check)")

        if eval_result is None:
            self._kv("eval", "n/a")
        else:
            self._kv("ppl",          _fmt(eval_result.ppl, ".4f"))
            self._kv("ppl_baseline", _fmt(eval_result.ppl_baseline, ".4f"))
            self._kv("ppl_delta",    _fmt(eval_result.ppl_delta, "+.4f"))
            self._kv("mmlu_score",   _fmt(eval_result.mmlu_score, ".4f"))
            self._kv("mmlu_baseline", _fmt(eval_result.mmlu_baseline, ".4f"))
            self._kv("mmlu_drop",    _fmt(eval_result.mmlu_drop, "+.4f"))
            if eval_result.task_scores:
                for t, s in eval_result.task_scores.items():
                    base = eval_result.task_baselines.get(t)
                    if base is None:
                        self._kv(f"task[{t}]", _fmt(s, ".4f"))
                    else:
                        self._kv(
                            f"task[{t}]",
                            f"{_fmt(s, '.4f')} (base {_fmt(base, '.4f')})",
                        )

        if bench_result is None:
            self._kv("bench", "n/a")
        else:
            self._kv("bench platform",        bench_result.platform or "n/a")
            self._kv("bench prefill_tok_s",   _fmt(bench_result.prefill_tok_per_s, ".1f"))
            self._kv("bench decode_tok_s",    _fmt(bench_result.decode_tok_per_s, ".1f"))
            self._kv("bench peak_mem_gb",     _fmt(bench_result.peak_memory_gb))
            self._kv("bench model_size_gb",   _fmt(bench_result.model_size_gb))
            # MBU 实测 (decode 带宽利用率)
            if hw.memory_bandwidth_gbs and bench_result.decode_tok_per_s > 0 \
                    and bench_result.model_size_gb > 0:
                used_bw = bench_result.decode_tok_per_s * bench_result.model_size_gb
                mbu = used_bw / hw.memory_bandwidth_gbs * 100
                self._kv("MBU%",              _fmt(mbu, ".1f"))
            # MFU 实测 (prefill 算力利用率)
            if hw.compute_flops_tflops and bench_result.prefill_tok_per_s > 0:
                # 粗估: 每 token 约 2 × params FLOPs, 这里用 model_size_gb / (bits/8)
                # 没有架构细节, 只做相对参考
                self._kv("MFU% (rough)", "see eval_runner")

        if verdict is None:
            self._kv("verdict", "n/a")
        else:
            self._kv("decision",       verdict.decision)
            self._kv("failed_gates",   verdict.failed_gates or "[]")
            self._kv("reasons",        verdict.reasons or "[]")
            if verdict.relaxation_hint:
                self._kv("relaxation_hint", verdict.relaxation_hint)
        logger.info("")

    # ---------------------------------------------------------
    # 5. 发布后: 注册表最终状态
    # ---------------------------------------------------------

    def report_post_publish(
        self,
        artifact: Optional[ArtifactRecord],
        decision: str,
    ) -> None:
        self._banner("post_publish", f"Registry Update ({decision})")
        if artifact is None:
            self._kv("artifact", "n/a")
        else:
            self._kv("artifact_id", artifact.artifact_id)
            self._kv("cluster_id",  artifact.cluster_id)
            self._kv("version",     artifact.version)
            self._kv("model_path",  artifact.model_path or "n/a")
            self._kv("decision",    decision)
            if artifact.decision_log:
                for i, line in enumerate(artifact.decision_log):
                    self._kv(f"decision_log[{i}]", line)
        logger.info("")


# ============================================================
# 工具函数
# ============================================================

def _dir_size_gb(path: Optional[str]) -> Optional[float]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    if p.is_file():
        return p.stat().st_size / 1e9
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total / 1e9 if total else None
