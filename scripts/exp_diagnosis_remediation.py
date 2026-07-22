#!/usr/bin/env python3
"""诊断驱动量化的闭环行为分析实验.

对应论文 Section 5.2 的三个分析实验:
  实验1: 诊断-修复闭环的收敛性 (per-neuron 修复组)
  实验2: 修复策略选择的 Agent 行为 (跳变类型 × 修复动作分布)
  实验3: 神经经元级精准修复 vs 全层修复 (比特开销对比)

核心循环:
  初始量化(2-bit) → 诊断跳变 → 修复plan → 重新量化 → 评估PPL → 循环

两组对比:
  Group A (per_neuron): Agent 的精准修复策略链 (protect_neurons → smooth → bump_bits → ...)
  Group B (full_layer): 传统全层修复 (每次失败直接 bump_bits)

输出:
  results/diagnosis_remediation/experiment_results.json — 结构化实验数据

Usage:
  python scripts/exp_diagnosis_remediation.py --model /path/to/model --max-rounds 5
  python scripts/exp_diagnosis_remediation.py --model /path/to/model --max-rounds 5 --quick
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant_agent.atomic.quantizer import AtomicQuantizer
from quant_agent.atomic.policy import AtomicPolicyEngine, create_default_atomic_config
from quant_agent.profiler.jump_detector import JumpDetector, JumpEvent
from quant_agent.profiler.lifecycle_tracer import LifecycleTrace, LayerSnapshot
from quant_agent.core.types import (
    AtomicLayerPlan,
    AtomicQuantPlan,
    DiagnosticReport,
    LayerDiagnostic,
    NeuronDiagnostic,
    RemediationAction,
    SensitivityProfile,
)
from quant_agent.config.schema import AtomicQuantConfig, HardwareConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("exp_diag_remediation")


# ============================================================
# 配置
# ============================================================

DEFAULT_MODEL = "/home/wangsf/maosw/used/model/qwen3_14B"
DEFAULT_CALIB = "/home/wangsf/maosw/quant_agent/eval/edge_task/SimuHome/data/benchmark"
DEFAULT_WIKI = "/home/wangsf/maosw/quant_agent/eval/general/wikitext2/raw/test.txt"
DEFAULT_OUTPUT = "/home/wangsf/maosw/quant_agent/results/diagnosis_remediation"


def make_quant_config(target_bits: int = 2) -> AtomicQuantConfig:
    """2-bit 量化配置."""
    return AtomicQuantConfig(
        initial_bits=4,
        target_bits=target_bits,
        min_bits=target_bits,
        max_compress_iterations=5,
        protect_ratio=0.05,
        outlier_threshold_sigma=3.0,
        smooth_alpha=0.5,
        jump_detection_method="iqr",
        trace_sample_count=1,
        oom_safe_mode=True,
        fp_trace_enabled=False,
        fp_trace_max_length=256,
        cpu_fallback_on_oom=True,
        linear_row_chunk_size=128,
        weight_runtime_mode="packed_fake_kernel",
        kv_initial_bits=8,
        kv_target_bits=4,
        kv_default_granularity="per_head",
    )


def make_hardware_config() -> HardwareConfig:
    return HardwareConfig(
        peak_memory_gb=40.0,
        target_platform="nvidia_cuda",
        max_batch_size=4,
        target_seq_len=2048,
    )


def make_initial_plan(model_name: str, num_layers: int = 40, bits: int = 2) -> AtomicQuantPlan:
    """生成初始量化 plan — 全部层统一 bits."""
    import uuid

    layers = []
    for i in range(num_layers):
        layers.append(AtomicLayerPlan(
            layer_idx=i,
            base_bits=bits,
            high_bits=bits,
            method="wsq",
            kv_bits=8,
            kv_granularity="per_head",
        ))
    return AtomicQuantPlan(
        plan_id=str(uuid.uuid4())[:8],
        model_name=model_name,
        layers=layers,
        source="exp_initial",
    )


# ============================================================
# 诊断报告构建 (从 agent_loop.py 移植)
# ============================================================

def build_diagnostic_report(
    trace: LifecycleTrace,
    jumps: list[JumpEvent],
) -> DiagnosticReport:
    """从 LifecycleTrace 和 JumpEvent 列表构建 DiagnosticReport."""
    layer_diags = []
    jump_layers = []
    high_error_layers = []
    compressible_layers = []

    snap_by_layer = {s.layer_idx: s for s in trace.snapshots}
    jump_by_layer = {j.layer_idx: j for j in jumps}

    for snap in trace.snapshots:
        idx = snap.layer_idx
        jump = jump_by_layer.get(idx)

        diag = LayerDiagnostic(
            layer_idx=idx,
            activation_mse=snap.activation_mse,
            activation_cosine=snap.activation_cosine,
            kv_key_mse=snap.kv_key_mse,
            kv_value_mse=snap.kv_value_mse,
            param_perturbation=snap.param_perturbation,
        )

        if jump is not None:
            diag.is_jump = True
            diag.jump_severity = jump.severity
            diag.error_gradient = jump.error_gradient
            jump_layers.append(idx)
            diag.top_error_neurons = [
                NeuronDiagnostic(
                    neuron_idx=nj.neuron_idx,
                    quant_error_contribution=nj.error,
                    is_jump=True,
                    weight_mse=nj.error,
                )
                for nj in jump.neuron_jumps[:20]
            ]

        if snap.activation_mse > 0.01:
            high_error_layers.append(idx)
        elif snap.activation_mse < 0.001:
            compressible_layers.append(idx)

        layer_diags.append(diag)

    return DiagnosticReport(
        layer_diagnostics=layer_diags,
        jump_layers=jump_layers,
        high_error_layers=high_error_layers,
        compressible_layers=compressible_layers,
        overall_activation_error=(
            sum(trace.error_curve) / max(len(trace.error_curve), 1)
        ),
        overall_kv_drift=(
            sum(trace.kv_drift_curve) / max(len(trace.kv_drift_curve), 1)
        ),
        overall_param_perturbation=(
            sum(trace.param_perturb_curve) / max(len(trace.param_perturb_curve), 1)
        ),
    )


# ============================================================
# 全层修复策略 (对比组)
# ============================================================

def plan_full_layer_remediation(
    current_plan: AtomicQuantPlan,
    diagnostics: DiagnosticReport,
    tried_fixes: set[str],
) -> tuple[AtomicQuantPlan, list[dict]]:
    """全层修复 — 对所有跳变层直接 bump_bits."""
    import uuid

    new_layers = []
    actions = []

    for layer_plan in current_plan.layers:
        idx = layer_plan.layer_idx
        fix_key = f"{idx}:bump_bits"

        if idx in diagnostics.jump_layers and fix_key not in tried_fixes:
            new_bits = min(layer_plan.base_bits * 2, 16)
            new_layers.append(AtomicLayerPlan(
                layer_idx=idx,
                base_bits=new_bits,
                high_bits=new_bits,
                method=layer_plan.method,
                kv_bits=layer_plan.kv_bits,
                kv_granularity=layer_plan.kv_granularity,
            ))
            actions.append({
                "layer": idx,
                "action": "bump_bits",
                "details": {"new_base_bits": new_bits},
            })
            tried_fixes.add(fix_key)
        else:
            new_layers.append(layer_plan)

    return AtomicQuantPlan(
        plan_id=str(uuid.uuid4())[:8],
        model_name=current_plan.model_name,
        layers=new_layers,
        source="exp_full_layer_remediation",
    ), actions


# ============================================================
# per-neuron 精准修复策略 (Agent 策略链)
# ============================================================

def plan_per_neuron_remediation(
    current_plan: AtomicQuantPlan,
    diagnostics: DiagnosticReport,
    jumps: list[JumpEvent],
    tried_fixes: set[str],
    config: AtomicQuantConfig,
) -> tuple[AtomicQuantPlan, list[dict]]:
    """Agent 的精准修复策略链 — 在当前 plan 基础上做定向修复.

    修复升级链 (neuron-level 精准 → layer-level 粗粒度):
    protect_neurons → smooth_neurons → bump_bits → bump_kv → switch_method → add_smooth → skip_layer

    与 full_layer 的区别: 先尝试 neuron-level 精准修复 (不影响整层精度),
    只在 neuron-level 全部失败后才升级到 layer-level.
    """
    import copy
    import uuid

    new_layers = [copy.deepcopy(l) for l in current_plan.layers]
    layer_by_idx = {l.layer_idx: l for l in new_layers}
    diag_by_layer = {d.layer_idx: d for d in diagnostics.layer_diagnostics}
    jump_by_layer = {j.layer_idx: j for j in jumps}

    actions = []

    # 所有需要修复的层 (跳变层 + 高误差层)
    target_layers = set(diagnostics.jump_layers) | set(diagnostics.high_error_layers)

    for layer_idx in sorted(target_layers):
        diag = diag_by_layer.get(layer_idx)
        if diag is None:
            continue
        layer_plan = layer_by_idx.get(layer_idx)
        if layer_plan is None:
            continue

        jump = jump_by_layer.get(layer_idx)
        jump_type = jump.jump_type.value if jump else ""

        action = _decide_remediation(layer_plan, diag, tried_fixes, config)
        if action["action"] == "ok":
            continue

        _apply_remediation(layer_plan, action)
        action["jump_type"] = jump_type
        actions.append(action)

    new_plan = AtomicQuantPlan(
        plan_id=str(uuid.uuid4())[:8],
        model_name=current_plan.model_name,
        layers=new_layers,
        source="exp_per_neuron_remediation",
    )
    return new_plan, actions


def _decide_remediation(
    plan: AtomicLayerPlan,
    diag: LayerDiagnostic,
    tried: set[str],
    config: AtomicQuantConfig,
) -> dict:
    """为单层决定补救动作, 避免重复已试过的修复.

    修复升级链 (neuron-level 低成本 → layer-level 高成本):
    protect_neurons (mixed precision, ~5% neurons at high_bits) →
    bump_bits (整层提升 base_bits) →
    skip_layer (整层 FP16)
    """
    layer_idx = plan.layer_idx
    fix_key = lambda action: f"{layer_idx}:{action}"

    # 优先: neuron-level 精准修复 — protect 的神经元用 high_bits, 其余保持 base_bits
    if diag.is_jump and diag.top_error_neurons:
        neuron_indices = [n.neuron_idx for n in diag.top_error_neurons]

        if fix_key("protect_neurons") not in tried:
            tried.add(fix_key("protect_neurons"))
            new_high = min(plan.base_bits * 2, 16)
            return {
                "layer": layer_idx,
                "action": "protect_neurons",
                "details": {
                    "protect_indices": neuron_indices,
                    "method": "outlier_split",
                    "high_bits": new_high,
                },
            }

    # 次选: layer-level 粗粒度修复 — 整层提升 bits
    if diag.is_jump:
        if fix_key("bump_bits") not in tried:
            tried.add(fix_key("bump_bits"))
            return {
                "layer": layer_idx,
                "action": "bump_bits",
                "details": {"new_base_bits": min(plan.base_bits * 2, 16)},
            }

    # 最后: 整层 FP16
    if fix_key("skip_layer") not in tried:
        tried.add(fix_key("skip_layer"))
        return {
            "layer": layer_idx,
            "action": "skip_layer",
            "details": {"keep_fp16": True},
        }

    return {"layer": layer_idx, "action": "ok", "details": {}}


def _apply_remediation(plan: AtomicLayerPlan, action: dict) -> None:
    """将补救动作应用到层计划."""
    if action["action"] == "protect_neurons":
        plan.protect_mask = action["details"].get("protect_indices", plan.protect_mask)
        plan.method = action["details"].get("method", "outlier_split")
        plan.high_bits = action["details"].get("high_bits", plan.high_bits)
    elif action["action"] == "bump_bits":
        plan.base_bits = action["details"].get("new_base_bits", plan.base_bits)
        plan.high_bits = plan.base_bits
        # bump_bits 后清除 protect_mask (整层已提升, 不再需要 neuron-level 保护)
        plan.protect_mask = None
        plan.method = "wsq"
    elif action["action"] == "skip_layer":
        plan.base_bits = 16
        plan.high_bits = 16
        plan.method = "uniform"
        plan.protect_mask = None


# ============================================================
# PPL 评估
# ============================================================

def eval_ppl_fast(model_path: str, wiki_text: str, original_model_path: str = "") -> float:
    """快速 PPL 评估 — 支持 packed atomic 模型.

    Args:
        model_path: 量化后模型目录 (packed atomic 或标准 HF)
        original_model_path: 原始 HF 模型路径 (packed 模型需先加载原始架构再替换)
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from quant_agent.atomic.packed_linear import is_packed_atomic_dir, load_packed_adapters

    logger.info(f"Loading model for PPL eval: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if is_packed_atomic_dir(model_path):
        # packed atomic 模型: 先加载原始 HF 架构, 再替换为 packed 权重
        if not original_model_path:
            # 尝试从 config.json 的 _model_name 字段获取原始路径
            config_path = os.path.join(model_path, "config.json")
            if os.path.exists(config_path):
                with open(config_path, "r") as f:
                    cfg = json.load(f)
                original_model_path = cfg.get("_model_name", "") or cfg.get("_original_model", "")

        if not original_model_path:
            raise FileNotFoundError(
                f"Packed atomic model at {model_path} requires original_model_path "
                "to load the base architecture."
            )

        logger.info(f"Loading base model from {original_model_path}, then applying packed adapters...")
        model = AutoModelForCausalLM.from_pretrained(
            original_model_path, torch_dtype=torch.float16, device_map="auto",
            trust_remote_code=True,
        )
        model = load_packed_adapters(model, model_path)
    else:
        # 标准 HF 模型
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto",
            trust_remote_code=True,
        )

    model.eval()
    device = next(model.parameters()).device

    input_ids = tokenizer(wiki_text, return_tensors="pt")["input_ids"]
    model_max = getattr(model.config, "max_position_embeddings", 2048)
    window_size = min(2048, model_max)
    stride = 2048
    # 限制总 token 数以加速评估 (前 65536 tokens 足够估计 PPL 趋势)
    max_eval_tokens = 65536
    if input_ids.size(1) > max_eval_tokens:
        input_ids = input_ids[:, :max_eval_tokens]
        logger.info(f"Truncated to {max_eval_tokens} tokens for faster eval")
    seq_len = input_ids.size(1)

    logger.info(f"PPL eval: {seq_len} tokens, window={window_size}, stride={stride}")

    nlls = []
    with torch.no_grad():
        for begin in range(0, seq_len - 1, stride):
            end = min(begin + window_size, seq_len)
            target_len = end - begin - 1
            if target_len <= 0:
                break

            ids = input_ids[:, begin:end].to(device)
            targets = ids.clone()
            if begin > 0:
                targets[:, :-target_len] = -100

            outputs = model(ids, labels=targets)
            neg_log_likelihood = outputs.loss
            nlls.append(neg_log_likelihood.item())

            if begin % (stride * 10) == 0:
                logger.info(f"  PPL progress: {begin}/{seq_len} tokens")

    ppl = math.exp(sum(nlls) / len(nlls)) if nlls else float("inf")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return ppl


# ============================================================
# 核心实验循环
# ============================================================

def run_remediation_loop(
    model_path: str,
    calib_data_dir: str,
    wiki_text: str,
    strategy: str,
    max_rounds: int,
    target_bits: int,
) -> dict:
    """运行诊断-修复闭环实验.

    Args:
        strategy: "per_neuron" (Agent策略链) 或 "full_layer" (全层修复对比组)
    """
    config = make_quant_config(target_bits=target_bits)
    hardware = make_hardware_config()
    quantizer = AtomicQuantizer(config)
    jump_detector = JumpDetector(method="iqr")

    model_name = os.path.basename(model_path)
    plan = make_initial_plan(model_name, num_layers=40, bits=target_bits)
    tried_fixes: set[str] = set()

    rounds_data = []
    total_actions_by_type: dict[str, int] = {}
    total_actions_by_jump_type: dict[str, dict[str, int]] = {}

    for round_idx in range(max_rounds + 1):
        round_start = time.time()
        logger.info(f"=== [{strategy}] Round {round_idx}/{max_rounds} ===")

        # 1. 量化
        logger.info(f"Quantizing with plan {plan.plan_id}...")
        quant_start = time.time()
        output_dir, trace = quantizer.quantize(
            model_path=model_path,
            plan=plan,
            calib_data_dir=calib_data_dir,
        )
        quant_time = time.time() - quant_start
        logger.info(f"Quantization done in {quant_time:.1f}s → {output_dir}")

        # 2. 诊断
        jumps = jump_detector.detect(trace)
        diagnostics = build_diagnostic_report(trace, jumps)

        jump_layers = [j.layer_idx for j in jumps]
        jump_types = {}
        neuron_jump_count = 0
        for j in jumps:
            jt = j.jump_type.value
            jump_types[jt] = jump_types.get(jt, 0) + 1
            neuron_jump_count += len(j.neuron_jumps)

        logger.info(
            f"Diagnosis: {len(jump_layers)} jump layers, "
            f"{neuron_jump_count} neuron jumps, types={jump_types}"
        )

        # 3. 评估 PPL
        logger.info("Evaluating PPL...")
        ppl_start = time.time()
        try:
            ppl = eval_ppl_fast(output_dir, wiki_text, original_model_path=model_path)
        except Exception as e:
            logger.error(f"PPL eval failed: {e}")
            ppl = float("inf")
        ppl_time = time.time() - ppl_start
        logger.info(f"PPL = {ppl:.3f} (eval time: {ppl_time:.1f}s)")

        # 4. 记录本轮数据
        round_data = {
            "round": round_idx,
            "plan_id": plan.plan_id,
            "quant_time_s": round(quant_time, 1),
            "ppl_time_s": round(ppl_time, 1),
            "total_time_s": round(time.time() - round_start, 1),
            "num_jump_layers": len(jump_layers),
            "jump_layers": jump_layers,
            "jump_types": jump_types,
            "num_neuron_jumps": neuron_jump_count,
            "overall_activation_mse": diagnostics.overall_activation_error,
            "overall_kv_drift": diagnostics.overall_kv_drift,
            "ppl": round(ppl, 3) if ppl != float("inf") else None,
            "actions": [],
            "bits_summary": _summarize_bits(plan),
        }
        rounds_data.append(round_data)

        # 5. 判断收敛
        if not jumps:
            logger.info(f"No jumps detected — converged at round {round_idx}!")
            break

        if round_idx >= max_rounds:
            logger.info(f"Max rounds reached ({max_rounds})")
            break

        # 6. 生成修复 plan
        if strategy == "per_neuron":
            # Agent 的精准修复策略链 — 在当前 plan 基础上做定向修复
            new_plan, actions = plan_per_neuron_remediation(
                current_plan=plan,
                diagnostics=diagnostics,
                jumps=jumps,
                tried_fixes=tried_fixes,
                config=config,
            )
            # 统计
            for a in actions:
                at = a["action"]
                total_actions_by_type[at] = total_actions_by_type.get(at, 0) + 1
                # 按跳变类型统计
                jt = a.get("jump_type", "")
                if jt:
                    if jt not in total_actions_by_jump_type:
                        total_actions_by_jump_type[jt] = {}
                    total_actions_by_jump_type[jt][at] = (
                        total_actions_by_jump_type[jt].get(at, 0) + 1
                    )
            round_data["actions"] = actions
            plan = new_plan

        elif strategy == "full_layer":
            # 全层修复对比组
            new_plan, actions = plan_full_layer_remediation(
                plan, diagnostics, tried_fixes
            )
            round_data["actions"] = actions
            for a in actions:
                at = a["action"]
                total_actions_by_type[at] = total_actions_by_type.get(at, 0) + 1
            plan = new_plan

        logger.info(
            f"Remediation: {len(actions)} actions, "
            f"tried_fixes={len(tried_fixes)}"
        )

    return {
        "strategy": strategy,
        "target_bits": target_bits,
        "model": model_path,
        "max_rounds": max_rounds,
        "rounds": rounds_data,
        "total_actions_by_type": total_actions_by_type,
        "total_actions_by_jump_type": total_actions_by_jump_type,
        "converged": len(rounds_data[-1]["jump_layers"]) == 0 if rounds_data else False,
    }


def _summarize_bits(plan: AtomicQuantPlan) -> dict:
    """统计 plan 的比特开销.

    对于 mixed precision 层 (protect_mask 非空):
      effective_bits = (n_protected * high_bits + (N - n_protected) * base_bits) / N
    对于 uniform 层:
      effective_bits = base_bits
    """
    bits_dist = {}
    total_effective = 0.0
    for l in plan.layers:
        if l.protect_mask and l.high_bits > l.base_bits:
            # mixed precision: 估算有效比特
            n_protected = len(l.protect_mask)
            # 近似每层神经元数 (Qwen3-14B: 5120 或 17408, 用 5120 估算)
            n_total = 5120
            eff = (n_protected * l.high_bits + (n_total - n_protected) * l.base_bits) / n_total
            key = f"{l.base_bits}bit+{len(l.protect_mask)}neurons@{l.high_bits}bit"
            bits_dist[key] = bits_dist.get(key, 0) + 1
            total_effective += eff
        else:
            bits_dist[l.base_bits] = bits_dist.get(l.base_bits, 0) + 1
            total_effective += l.base_bits
    bits_dist["_avg_effective_bits"] = round(total_effective / len(plan.layers), 2)
    return bits_dist


# ============================================================
# 比特开销计算 (实验3)
# ============================================================

def compute_bit_cost(plan: AtomicQuantPlan, num_layers: int = 40) -> dict:
    """计算 plan 的总比特开销.

    Returns:
        total_bits: 总比特数 (sum of base_bits * num_neurons_per_layer)
        per_layer_bits: 每层比特数
    """
    # 近似: 每层参数量相同, 用 base_bits 之和作为开销指标
    total_bits = sum(l.base_bits for l in plan.layers)
    per_layer = {l.layer_idx: l.base_bits for l in plan.layers}

    # 神经元级修复的额外精度开销
    # protect_mask 中的神经元保持高精度 (high_bits)
    protected_neurons = 0
    for l in plan.layers:
        if l.protect_mask:
            protected_neurons += len(l.protect_mask)

    return {
        "total_bits": total_bits,
        "avg_bits_per_layer": total_bits / num_layers,
        "protected_neurons": protected_neurons,
        "per_layer_bits": per_layer,
    }


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="诊断驱动量化闭环实验")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--calib", type=str, default=DEFAULT_CALIB)
    parser.add_argument("--wiki", type=str, default=DEFAULT_WIKI)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--target-bits", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="快速模式: 只跑2轮, 跳过PPL")
    parser.add_argument("--strategy", choices=["both", "per_neuron", "full_layer"],
                        default="both")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # 加载 wikitext2
    logger.info(f"Loading WikiText-2 from {args.wiki}")
    with open(args.wiki, "r", encoding="utf-8") as f:
        wiki_text = f.read()
    logger.info(f"WikiText-2 loaded: {len(wiki_text)} chars")

    max_rounds = 2 if args.quick else args.max_rounds
    results = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "target_bits": args.target_bits,
        "max_rounds": max_rounds,
        "quick_mode": args.quick,
    }

    # Group A: per-neuron 修复
    if args.strategy in ("both", "per_neuron"):
        logger.info("=" * 60)
        logger.info("Group A: per-neuron remediation (Agent strategy)")
        logger.info("=" * 60)
        results["per_neuron"] = run_remediation_loop(
            model_path=args.model,
            calib_data_dir=args.calib,
            wiki_text=wiki_text,
            strategy="per_neuron",
            max_rounds=max_rounds,
            target_bits=args.target_bits,
        )

    # Group B: 全层修复
    if args.strategy in ("both", "full_layer"):
        logger.info("=" * 60)
        logger.info("Group B: full-layer remediation (baseline)")
        logger.info("=" * 60)
        results["full_layer"] = run_remediation_loop(
            model_path=args.model,
            calib_data_dir=args.calib,
            wiki_text=wiki_text,
            strategy="full_layer",
            max_rounds=max_rounds,
            target_bits=args.target_bits,
        )

    # 计算比特开销对比 (实验3)
    if "per_neuron" in results and "full_layer" in results:
        logger.info("Computing bit cost comparison...")
        # 用最后一轮的 plan 计算比特开销
        # (需要从plan对象计算, 这里用 rounds 数据近似)
        pn_final = results["per_neuron"]["rounds"][-1] if results["per_neuron"]["rounds"] else {}
        fl_final = results["full_layer"]["rounds"][-1] if results["full_layer"]["rounds"] else {}

        results["bit_cost_comparison"] = {
            "per_neuron_final_bits": pn_final.get("bits_summary", {}),
            "full_layer_final_bits": fl_final.get("bits_summary", {}),
            "per_neuron_total_actions": sum(
                len(r.get("actions", [])) for r in results["per_neuron"]["rounds"]
            ),
            "full_layer_total_actions": sum(
                len(r.get("actions", [])) for r in results["full_layer"]["rounds"]
            ),
        }

    # 保存结果
    output_file = os.path.join(args.output, "experiment_results.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Results saved to {output_file}")

    # 打印摘要
    print("\n" + "=" * 60)
    print("实验摘要")
    print("=" * 60)
    for group in ["per_neuron", "full_layer"]:
        if group not in results:
            continue
        r = results[group]
        print(f"\n[{group}]")
        print(f"  收敛: {'是' if r['converged'] else '否'}")
        for rd in r["rounds"]:
            ppl_str = f"PPL={rd['ppl']}" if rd['ppl'] else "PPL=N/A"
            print(
                f"  Round {rd['round']}: "
                f"jumps={rd['num_jump_layers']}, "
                f"neurons={rd['num_neuron_jumps']}, "
                f"{ppl_str}, "
                f"actions={len(rd['actions'])}, "
                f"bits={rd['bits_summary']}"
            )
        print(f"  动作统计: {r['total_actions_by_type']}")
        if r['total_actions_by_jump_type']:
            print(f"  按跳变类型: {r['total_actions_by_jump_type']}")

    if "bit_cost_comparison" in results:
        print(f"\n比特开销对比:")
        print(f"  per_neuron: {results['bit_cost_comparison']['per_neuron_final_bits']}")
        print(f"  full_layer: {results['bit_cost_comparison']['full_layer_final_bits']}")


if __name__ == "__main__":
    main()
