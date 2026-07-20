#!/usr/bin/env python
"""WSQ (Lloyd-Max) 全量量化 Qwen3-14B + PPL 评测.

所有 40 层使用 WSQ method, 4-bit, group_size=128, 无 AWQ scaling。
量化完成后自动评测 PPL (WikiText-2)。

Usage:
    python scripts/run_wsq_quant.py

    # 指定模型路径
    python scripts/run_wsq_quant.py --model /path/to/fp16_model

    # 跳过 FP16 baseline (已知值)
    python scripts/run_wsq_quant.py --skip-baseline --fp16-ppl 8.128

    # 只量化不评测
    python scripts/run_wsq_quant.py --skip-eval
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
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("wsq_quant")


def parse_args():
    parser = argparse.ArgumentParser(description="WSQ 全量量化 + PPL 评测")
    parser.add_argument("--model", type=str, default="/home/wangsf/maosw/used/model/qwen3_14B")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="量化模型输出目录 (默认: {model}_atomic_wsq)")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--fp16-ppl", type=float, default=0.0)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--ppl-data", type=str, default="eval/general/wikitext2/raw/test.txt")
    parser.add_argument("--result-file", type=str, default="./results/wsq_quant_results.json")
    return parser.parse_args()


def eval_ppl(model, tokenizer, device, text: str, stride: int = 512) -> float:
    import torch

    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    model_max = getattr(model.config, "max_position_embeddings", 2048)
    window_size = min(2048, model_max)
    seq_len = input_ids.size(1)

    logger.info(f"PPL eval: {seq_len} tokens, window={window_size}, stride={stride}")

    nlls = []
    count = 0
    for begin in range(0, seq_len - 1, stride):
        end = min(begin + window_size, seq_len)
        target_len = end - begin - 1
        if target_len <= 0:
            break

        ids = input_ids[:, begin:end].to(device)
        targets = ids.clone()
        if begin > 0:
            targets[:, :-target_len] = -100

        with torch.no_grad():
            outputs = model(ids, labels=targets)
            nll = outputs.loss.item() * target_len

        nlls.append(nll)
        count += target_len

    ppl = math.exp(sum(nlls) / count) if count > 0 else float("inf")
    return ppl


def load_wikitext(path: str) -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    results = {"model": args.model, "method": "wsq", "bits": args.bits, "group_size": args.group_size}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    wikitext_text = load_wikitext(args.ppl_data)
    logger.info(f"WikiText-2: {len(wikitext_text)} chars")

    # --- Step 1: FP16 baseline PPL ---
    if not args.skip_baseline and not args.skip_eval:
        logger.info("=== Step 1: FP16 Baseline PPL ===")
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
        )
        model.eval()
        fp16_ppl = eval_ppl(model, tokenizer, next(model.parameters()).device, wikitext_text)
        logger.info(f"FP16 PPL: {fp16_ppl:.4f}")
        results["fp16_ppl"] = fp16_ppl
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    elif args.fp16_ppl > 0:
        results["fp16_ppl"] = args.fp16_ppl
        logger.info(f"Using provided FP16 PPL: {args.fp16_ppl}")

    # --- Step 2: WSQ Quantization ---
    logger.info("=== Step 2: WSQ Quantization (all 40 layers) ===")
    from quant_agent.core.types import AtomicLayerPlan, AtomicQuantPlan
    from quant_agent.atomic.quantizer import AtomicQuantizer
    from quant_agent.config.schema import AtomicQuantConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True,
    )
    model.eval()
    num_layers = len(model.model.layers)
    del model
    gc.collect()

    layers = [
        AtomicLayerPlan(
            layer_idx=i,
            base_bits=args.bits,
            high_bits=args.bits,
            method="wsq",
            jump_group_size=64,
            kv_bits=16,
            kv_granularity="per_head",
        )
        for i in range(num_layers)
    ]

    plan = AtomicQuantPlan(
        plan_id="wsq_full",
        model_name=args.model,
        layers=layers,
        source="wsq_direct",
    )

    config = AtomicQuantConfig(
        initial_bits=args.bits,
        target_bits=args.bits,
        min_bits=args.bits,
        fp_trace_enabled=False,
        weight_runtime_mode="packed_fake_kernel",
        cpu_fallback_on_oom=True,
    )

    quantizer = AtomicQuantizer(config)
    start_time = time.time()
    output_dir, trace = quantizer.quantize(
        model_path=args.model,
        plan=plan,
        calib_data_dir="",
    )
    quant_elapsed = time.time() - start_time

    if args.output_dir:
        import shutil
        if os.path.exists(args.output_dir):
            shutil.rmtree(args.output_dir)
        shutil.move(output_dir, args.output_dir)
        output_dir = args.output_dir

    logger.info(f"Quantization done in {quant_elapsed:.1f}s → {output_dir}")
    results["output_dir"] = output_dir
    results["quant_elapsed"] = quant_elapsed

    if trace.param_perturb_curve:
        mean_perturb = sum(trace.param_perturb_curve) / len(trace.param_perturb_curve)
        results["mean_param_perturbation"] = mean_perturb
        logger.info(f"Mean param perturbation: {mean_perturb:.6e}")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Step 3: Evaluate quantized PPL ---
    if not args.skip_eval:
        logger.info("=== Step 3: WSQ Quantized PPL ===")
        import torch.nn as nn
        from quant_agent.evaluator.model_loader import load_causal_lm_for_inference
        from quant_agent.atomic.packed_linear import PackedLinearAdapter
        from quant_agent.atomic.ops import AtomicOps

        model = load_causal_lm_for_inference(output_dir, device="cpu")
        tokenizer = AutoTokenizer.from_pretrained(output_dir, trust_remote_code=True)

        replaced = 0
        for name_m, module in list(model.named_modules()):
            if isinstance(module, PackedLinearAdapter):
                rows = []
                biases = []
                awq_s = module.awq_scale if module.awq_scale.numel() else None
                for chunk in module.chunks:
                    qw = chunk.to_quantized_weight(awq_scale=awq_s)
                    rows.append(AtomicOps.dequantize(qw).float())
                    if chunk.bias.numel():
                        biases.append(chunk.bias.float())
                weight = torch.cat(rows, dim=0).half()
                linear = nn.Linear(module.in_features, module.out_features, bias=len(biases) > 0)
                linear.weight.data = weight
                if biases:
                    linear.bias.data = torch.cat(biases, dim=0).half()
                parent = model
                parts = name_m.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], linear)
                replaced += 1

        logger.info(f"Dequantized {replaced} PackedLinearAdapter → nn.Linear")

        if torch.cuda.is_available():
            model = model.to("cuda")
            eval_device = torch.device("cuda")
        else:
            eval_device = torch.device("cpu")

        model.eval()
        wsq_ppl = eval_ppl(model, tokenizer, eval_device, wikitext_text)
        logger.info(f"WSQ PPL: {wsq_ppl:.4f}")
        results["wsq_ppl"] = wsq_ppl

        fp16_ppl = results.get("fp16_ppl", 0)
        if fp16_ppl > 0:
            delta = wsq_ppl - fp16_ppl
            delta_pct = delta / fp16_ppl * 100
            results["ppl_delta"] = delta
            results["ppl_delta_pct"] = delta_pct
            logger.info(f"ΔPPL: {delta:+.4f} ({delta_pct:+.2f}%)")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- Summary ---
    print("\n" + "=" * 70)
    print("WSQ (Lloyd-Max) Quantization Results")
    print("=" * 70)
    print(f"  Model:        {args.model}")
    print(f"  Method:       WSQ (Lloyd-Max optimal, 16 non-uniform levels)")
    print(f"  Bits:         {args.bits} (effective ~4.125 with group scales)")
    print(f"  Group size:   {args.group_size}")
    print(f"  AWQ scaling:  disabled (incompatible with WSQ)")
    print(f"  Quant time:   {quant_elapsed:.1f}s")
    print(f"  Output:       {output_dir}")

    if "fp16_ppl" in results and results["fp16_ppl"] > 0:
        print(f"\n  FP16 PPL:     {results['fp16_ppl']:.4f}")
    if "wsq_ppl" in results:
        print(f"  WSQ PPL:      {results['wsq_ppl']:.4f}")
    if "ppl_delta" in results:
        print(f"  ΔPPL:         {results['ppl_delta']:+.4f} ({results['ppl_delta_pct']:+.2f}%)")
    print("=" * 70)

    result_path = Path(args.result_file)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Results saved to: {result_path}")


if __name__ == "__main__":
    main()
