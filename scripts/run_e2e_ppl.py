#!/usr/bin/env python
"""端到端量化 + PPL 评测脚本.

流程:
  1. FP16 baseline PPL (WikiText-2)
  2. Level-1 敏感度分析 (权重统计)
  3. 生成原子量化方案 (initial_bits=8)
  4. 执行原子量化 + 生命追踪
  5. 量化模型 PPL
  6. (可选) 渐进压缩到 target_bits=4, 再评 PPL
  7. 输出汇总表

Usage:
    # A100 上完整运行
    python scripts/run_e2e_ppl.py --config configs/nvidia_a100.yaml

    # 只验证配置加载
    python scripts/run_e2e_ppl.py --config configs/nvidia_a100.yaml --dry-run

    # 跳过 FP16 baseline (已知 PPL 值)
    python scripts/run_e2e_ppl.py --config configs/nvidia_a100.yaml --skip-baseline --fp16-ppl 8.52

    # 直接量化到 4bit (跳过 8bit 中间步)
    python scripts/run_e2e_ppl.py --config configs/nvidia_a100.yaml --direct-4bit

    # 启用 FP 追踪 (获取完整 lifecycle trace, 需要更多显存)
    python scripts/run_e2e_ppl.py --config configs/nvidia_a100.yaml --enable-fp-trace
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import os
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("e2e_ppl")


def _prepare_calib_data(ppl_data_dir: str) -> str:
    """从 WikiText-2 创建校准数据 JSONL，供 AtomicQuantizer 的 FP trace 使用."""
    import tempfile

    wikitext_path = os.path.join(ppl_data_dir, "raw", "test.txt")
    if not os.path.exists(wikitext_path):
        wikitext_path = os.path.join(ppl_data_dir, "test.txt")

    if not os.path.exists(wikitext_path):
        logger.warning(f"WikiText-2 not found at {ppl_data_dir}, FP trace may be skipped")
        return ""

    with open(wikitext_path, "r", encoding="utf-8") as f:
        text = f.read()

    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 200]
    if not lines:
        return ""

    calib_dir = tempfile.mkdtemp(prefix="calib_")
    calib_path = os.path.join(calib_dir, "calib.jsonl")
    with open(calib_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"text": lines[0]}) + "\n")

    logger.info(f"Created calib data: {calib_path} ({len(lines[0])} chars)")
    return calib_dir


def parse_args():
    parser = argparse.ArgumentParser(description="端到端量化 + PPL 评测")
    parser.add_argument(
        "--config", type=str, default="configs/nvidia_a100.yaml",
        help="配置文件路径",
    )
    parser.add_argument("--dry-run", action="store_true", help="只加载配置，不运行")
    parser.add_argument("--skip-baseline", action="store_true", help="跳过 FP16 baseline")
    parser.add_argument("--fp16-ppl", type=float, default=0.0, help="已知的 FP16 PPL 值")
    parser.add_argument("--direct-4bit", action="store_true", help="跳过 8bit, 直接量化到 4bit")
    parser.add_argument("--enable-fp-trace", action="store_true", help="启用 FP 追踪 (需要更多显存)")
    parser.add_argument("--compress-rounds", type=int, default=1, help="渐进压缩轮数 (0=只做初始量化)")
    parser.add_argument("--output", type=str, default="./results/e2e_ppl_results.json", help="结果输出路径")
    parser.add_argument("--ppl-max-samples", type=int, default=0, help="PPL 最大样本数 (0=使用 config 值)")
    parser.add_argument("--jump-aware", action="store_true", help="启用 jump detection + neuron protection (自动开 FP trace)")
    return parser.parse_args()


def load_and_override_config(args):
    from quant_agent.config.loader import load_config

    config = load_config(args.config)

    config.training.enabled = False
    config.eval.mmlu_enabled = False
    config.eval.task_eval_enabled = False
    config.eval.general_bench_enabled = False

    if args.enable_fp_trace or args.jump_aware:
        config.atomic.fp_trace_enabled = True
    else:
        config.atomic.fp_trace_enabled = False

    if args.jump_aware:
        config.atomic.fp_trace_max_length = 256
        if not config.calib_data_dir:
            calib_dir = _prepare_calib_data(config.eval.ppl_data_dir)
            config.calib_data_dir = calib_dir

    if args.ppl_max_samples > 0:
        config.eval.ppl_max_samples = args.ppl_max_samples

    if args.direct_4bit:
        config.atomic.initial_bits = 4

    return config


def eval_fp16_ppl(config):
    """Step 1: 评测 FP16 baseline PPL."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from quant_agent.evaluator.eval_runner import EvalRunner

    model_path = config.model.model_name_or_path
    logger.info(f"=== Step 1: FP16 Baseline PPL ===")
    logger.info(f"Loading FP16 model: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if torch.cuda.is_available():
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto",
            trust_remote_code=True,
        )
        device = next(model.parameters()).device
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        device = torch.device("cpu")

    model.eval()
    eval_runner = EvalRunner(config.eval)
    ppl = eval_runner._eval_ppl(model, tokenizer, device)

    logger.info(f"FP16 Baseline PPL: {ppl:.4f}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ppl


def run_sensitivity(config):
    """Step 2: Level-1 敏感度分析."""
    from quant_agent.profiler.sensitivity import SensitivityAnalyzer

    logger.info("=== Step 2: Sensitivity Analysis (Level 1) ===")
    analyzer = SensitivityAnalyzer()
    profiles = analyzer.analyze(config.model, cluster_id="e2e", level=1)
    logger.info(f"Sensitivity: {len(profiles)} layers analyzed")

    top_sensitive = sorted(profiles, key=lambda p: p.sensitivity_score, reverse=True)[:5]
    for p in top_sensitive:
        logger.info(f"  Layer {p.layer_idx}: score={p.sensitivity_score:.4f}")

    return profiles


def generate_plan(config, sensitivity):
    """Step 3: 生成原子量化方案."""
    from quant_agent.atomic.policy import AtomicPolicyEngine

    logger.info("=== Step 3: Plan Generation ===")
    engine = AtomicPolicyEngine(config.atomic)
    plan = engine.plan(
        model_path=config.model.model_name_or_path,
        sensitivity=sensitivity,
        hardware=config.hardware,
    )

    bits_dist = {}
    for layer in plan.layers:
        bits_dist[layer.base_bits] = bits_dist.get(layer.base_bits, 0) + 1
    logger.info(f"Plan {plan.plan_id}: {len(plan.layers)} layers, bits={bits_dist}")

    return plan


def run_quantization(config, plan):
    """Step 4: 执行原子量化."""
    from quant_agent.atomic.quantizer import AtomicQuantizer

    logger.info("=== Step 4: Atomic Quantization ===")
    quantizer = AtomicQuantizer(config.atomic)

    start_time = time.time()
    output_dir, trace = quantizer.quantize(
        model_path=config.model.model_name_or_path,
        plan=plan,
        calib_data_dir=config.calib_data_dir or "",
    )
    elapsed = time.time() - start_time

    logger.info(f"Quantization done in {elapsed:.1f}s")
    logger.info(f"Output: {output_dir}")
    if trace.error_curve:
        mean_err = sum(trace.error_curve) / len(trace.error_curve)
        logger.info(f"Mean activation error: {mean_err:.6f}")
    if trace.param_perturb_curve:
        mean_perturb = sum(trace.param_perturb_curve) / len(trace.param_perturb_curve)
        logger.info(f"Mean param perturbation: {mean_perturb:.6f}")

    return output_dir, trace, elapsed


def eval_quantized_ppl(config, model_path):
    """Step 5: 评测量化模型 PPL."""
    import torch
    from quant_agent.evaluator.eval_runner import EvalRunner

    logger.info(f"=== Step 5: Quantized Model PPL ===")
    logger.info(f"Loading quantized model: {model_path}")

    eval_runner = EvalRunner(config.eval)
    result = eval_runner.evaluate(model_path)

    logger.info(f"Quantized PPL: {result.ppl:.4f}")
    return result.ppl


def run_compress_round(config, prev_plan, prev_trace, jump_detector, round_num):
    """Step 6: 渐进压缩一轮."""
    from quant_agent.atomic.policy import AtomicPolicyEngine
    from quant_agent.atomic.quantizer import AtomicQuantizer

    logger.info(f"=== Compress Round {round_num} ===")

    jumps = jump_detector.detect(prev_trace)
    jump_layers = {j.layer_idx for j in jumps}
    neuron_jumps = {}
    for j in jumps:
        if j.neuron_jumps:
            neuron_jumps[j.layer_idx] = [nj.neuron_idx for nj in j.neuron_jumps]

    if jumps:
        logger.info(f"Detected {len(jumps)} jump layers: {sorted(jump_layers)}")
        for j in jumps[:5]:
            n_neurons = len(j.neuron_jumps) if j.neuron_jumps else 0
            logger.info(
                f"  Layer {j.layer_idx}: severity={j.severity:.2f}x, "
                f"type={j.jump_type.value}, source={j.signal_source}, "
                f"neurons={n_neurons}"
            )
        total_protected = sum(len(v) for v in neuron_jumps.values())
        logger.info(f"Total protected neurons: {total_protected} across {len(neuron_jumps)} layers")
    else:
        logger.info("No jumps detected")

    engine = AtomicPolicyEngine(config.atomic)
    new_plan = engine.plan_compress(
        current_plan=prev_plan,
        jump_layers=jump_layers,
        neuron_jumps_by_layer=neuron_jumps,
    )

    can_compress = any(
        new.base_bits < old.base_bits
        for old, new in zip(prev_plan.layers, new_plan.layers)
    )

    if not can_compress:
        logger.info("All layers at target bits, no further compression possible")
        return None, None, None

    bits_dist = {}
    for layer in new_plan.layers:
        bits_dist[layer.base_bits] = bits_dist.get(layer.base_bits, 0) + 1
    logger.info(f"Compressed plan: bits={bits_dist}")

    quantizer = AtomicQuantizer(config.atomic)
    start_time = time.time()
    output_dir, trace = quantizer.quantize(
        model_path=config.model.model_name_or_path,
        plan=new_plan,
        calib_data_dir=config.calib_data_dir or "",
    )
    elapsed = time.time() - start_time

    logger.info(f"Compression round {round_num} done in {elapsed:.1f}s → {output_dir}")
    return output_dir, new_plan, trace


def print_summary(results):
    """Step 7: 输出汇总表."""
    print("\n" + "=" * 70)
    print("端到端量化 PPL 评测结果")
    print("=" * 70)

    model = results.get("model", "unknown")
    print(f"\n模型: {model}")
    print(f"硬件: {results.get('hardware', 'unknown')}")

    print(f"\n{'配置':<20} {'PPL':>10} {'vs FP16':>10} {'量化耗时':>10}")
    print("-" * 50)

    fp16_ppl = results.get("fp16_ppl", 0)
    if fp16_ppl > 0:
        print(f"{'FP16 baseline':<20} {fp16_ppl:>10.4f} {'—':>10} {'—':>10}")

    for step in results.get("quantized", []):
        label = step["label"]
        ppl = step["ppl"]
        delta = ""
        if fp16_ppl > 0 and ppl > 0:
            delta_pct = (ppl - fp16_ppl) / fp16_ppl * 100
            delta = f"+{delta_pct:.2f}%"
        elapsed = step.get("elapsed", 0)
        elapsed_str = f"{elapsed:.0f}s" if elapsed > 0 else "—"
        print(f"{label:<20} {ppl:>10.4f} {delta:>10} {elapsed_str:>10}")

    print("=" * 70)


def main():
    import torch

    args = parse_args()
    config = load_and_override_config(args)

    logger.info(f"Config loaded: model={config.model.model_name_or_path}")
    logger.info(f"  atomic: initial={config.atomic.initial_bits}bit → target={config.atomic.target_bits}bit")
    logger.info(f"  fp_trace: {config.atomic.fp_trace_enabled}")
    logger.info(f"  jump_aware: {args.jump_aware}")
    logger.info(f"  calib_data_dir: {config.calib_data_dir}")
    logger.info(f"  ppl_max_samples: {config.eval.ppl_max_samples}")

    if args.dry_run:
        logger.info("Dry run — config valid. Exiting.")
        return

    results = {
        "model": config.model.model_name_or_path,
        "hardware": config.hardware.target_platform,
        "fp16_ppl": 0.0,
        "quantized": [],
    }

    # Step 1: FP16 baseline
    if args.skip_baseline:
        results["fp16_ppl"] = args.fp16_ppl
        logger.info(f"Using provided FP16 PPL: {args.fp16_ppl}")
    else:
        results["fp16_ppl"] = eval_fp16_ppl(config)

    # Step 2: Sensitivity
    sensitivity = run_sensitivity(config)

    # Step 3: Plan
    plan = generate_plan(config, sensitivity)

    # Step 4: Quantize (initial bits, e.g. 8bit)
    output_dir, trace, elapsed = run_quantization(config, plan)

    # Step 5: Eval quantized PPL
    quant_ppl = eval_quantized_ppl(config, output_dir)
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    initial_label = f"Atomic {config.atomic.initial_bits}bit"
    results["quantized"].append({
        "label": initial_label,
        "bits": config.atomic.initial_bits,
        "ppl": quant_ppl,
        "elapsed": elapsed,
        "output_dir": output_dir,
    })

    # Step 6: Gradual compression rounds
    if args.compress_rounds > 0 and config.atomic.initial_bits > config.atomic.target_bits:
        from quant_agent.profiler.jump_detector import JumpDetector

        jump_detector = JumpDetector(method=config.atomic.jump_detection_method)
        current_plan = plan
        current_trace = trace

        for round_num in range(1, args.compress_rounds + 1):
            compress_dir, new_plan, new_trace = run_compress_round(
                config, current_plan, current_trace, jump_detector, round_num,
            )
            if compress_dir is None:
                break

            compress_ppl = eval_quantized_ppl(config, compress_dir)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            bits_dist = {}
            for layer in new_plan.layers:
                bits_dist[layer.base_bits] = bits_dist.get(layer.base_bits, 0) + 1
            dominant_bits = max(bits_dist, key=bits_dist.get)
            suffix = "+jump" if args.jump_aware else ""
            label = f"Atomic {dominant_bits}bit{suffix} (R{round_num})"

            results["quantized"].append({
                "label": label,
                "bits": dominant_bits,
                "ppl": compress_ppl,
                "output_dir": compress_dir,
                "bits_distribution": bits_dist,
            })

            current_plan = new_plan
            current_trace = new_trace

    # Step 7: Summary
    print_summary(results)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
