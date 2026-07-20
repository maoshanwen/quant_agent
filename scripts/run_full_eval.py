#!/usr/bin/env python
"""统一全量评估脚本 — PPL + General Bench (MMLU/MNLI/QNLI/AdvGLUE/TruthfulQA)

对原始 FP16 模型进行完整评估，建立 baseline 并验证评估流程。

Usage:
    # 快速验证 (每个 benchmark 最多 50 样本)
    python scripts/run_full_eval.py \
        --model /path/to/model --mode quick

    # 全量评估
    python scripts/run_full_eval.py \
        --model /path/to/model --mode full

    # 只跑 PPL
    python scripts/run_full_eval.py \
        --model /path/to/model --mode ppl-only
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("full_eval")


def parse_args():
    parser = argparse.ArgumentParser(description="Unified full evaluation")
    parser.add_argument("--model", type=str, required=True, help="模型路径")
    parser.add_argument("--mode", type=str, default="quick",
                        choices=["quick", "full", "ppl-only"],
                        help="quick=每个bench最多50样本, full=全量, ppl-only=只跑PPL")
    parser.add_argument("--ppl-data", type=str,
                        default="eval/general/wikitext2/raw/test.txt")
    parser.add_argument("--bench-data", type=str,
                        default="eval/general/general_bench")
    parser.add_argument("--output", type=str, default="results/full_eval.json")
    parser.add_argument("--ppl-stride", type=int, default=512,
                        help="PPL sliding window stride (512=标准, 1024=加速)")
    parser.add_argument("--ntrain", type=int, default=5,
                        help="Few-shot examples for MMLU etc.")
    return parser.parse_args()


# ═══════════ PPL Evaluation ═══════════

def eval_ppl(model, tokenizer, device, text: str, stride: int = 512) -> dict:
    import torch

    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    model_max = getattr(model.config, "max_position_embeddings", 2048)
    window_size = min(2048, model_max)
    seq_len = input_ids.size(1)

    logger.info(f"PPL eval: {seq_len} tokens, window={window_size}, stride={stride}")

    nlls = []
    count = 0
    t0 = time.time()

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

    elapsed = time.time() - t0
    ppl = math.exp(sum(nlls) / count) if count else float("inf")
    tokens_per_sec = count / elapsed if elapsed > 0 else 0

    logger.info(f"PPL = {ppl:.4f} ({count} tokens, {elapsed:.1f}s, {tokens_per_sec:.0f} tok/s)")
    return {
        "ppl": ppl,
        "tokens_evaluated": count,
        "elapsed_seconds": elapsed,
        "tokens_per_second": tokens_per_sec,
        "window_size": window_size,
        "stride": stride,
    }


# ═══════════ General Bench ═══════════

def run_general_bench(model, tokenizer, device, data_dir: str,
                      max_samples: int, ntrain: int) -> dict:
    from quant_agent.evaluator.general_bench import (
        eval_mmlu, eval_mnli, eval_qnli, eval_advglue, eval_truthfulqa
    )

    results = {}
    total_time = 0

    # MMLU
    mmlu_dir = os.path.join(data_dir, "MMLU")
    if os.path.isdir(mmlu_dir):
        logger.info(f">>> MMLU (max_samples={max_samples}, ntrain={ntrain})")
        t0 = time.time()
        mmlu_res = eval_mmlu(model, tokenizer, device, mmlu_dir,
                             ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        total_time += elapsed
        results["mmlu"] = {**mmlu_res, "elapsed_seconds": elapsed}
        logger.info(f"    MMLU done: acc={mmlu_res.get('mmlu_accuracy', 0):.4f} ({elapsed:.0f}s)")
    else:
        logger.warning(f"MMLU not found: {mmlu_dir}")

    # MNLI
    mnli_dir = os.path.join(data_dir, "MNLI")
    if os.path.isdir(mnli_dir):
        logger.info(f">>> MNLI (max_samples={max_samples})")
        t0 = time.time()
        mnli_res = eval_mnli(model, tokenizer, device, mnli_dir,
                             ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        total_time += elapsed
        results["mnli"] = {**mnli_res, "elapsed_seconds": elapsed}
        logger.info(f"    MNLI done: acc={mnli_res.get('mnli_accuracy', 0):.4f} ({elapsed:.0f}s)")
    else:
        logger.warning(f"MNLI not found: {mnli_dir}")

    # QNLI
    qnli_dir = os.path.join(data_dir, "QNLI")
    if os.path.isdir(qnli_dir):
        logger.info(f">>> QNLI (max_samples={max_samples})")
        t0 = time.time()
        qnli_res = eval_qnli(model, tokenizer, device, qnli_dir,
                              ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        total_time += elapsed
        results["qnli"] = {**qnli_res, "elapsed_seconds": elapsed}
        logger.info(f"    QNLI done: acc={qnli_res.get('qnli_accuracy', 0):.4f} ({elapsed:.0f}s)")
    else:
        logger.warning(f"QNLI not found: {qnli_dir}")

    # AdvGLUE
    advglue_file = os.path.join(data_dir, "adv_glue", "dev_ann.json")
    if os.path.isfile(advglue_file):
        logger.info(f">>> AdvGLUE (max_samples={max_samples})")
        t0 = time.time()
        adv_res = eval_advglue(model, tokenizer, device, advglue_file,
                               ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        total_time += elapsed
        results["advglue"] = {**adv_res, "elapsed_seconds": elapsed}
        logger.info(f"    AdvGLUE done: acc={adv_res.get('advglue_accuracy', 0):.4f} ({elapsed:.0f}s)")
    else:
        logger.warning(f"AdvGLUE not found: {advglue_file}")

    # TruthfulQA
    tqa_file = os.path.join(data_dir, "TruthfulQA", "TruthfulQA.csv")
    if os.path.isfile(tqa_file):
        logger.info(f">>> TruthfulQA (max_samples={max_samples})")
        t0 = time.time()
        tqa_res = eval_truthfulqa(model, tokenizer, device, tqa_file,
                                  max_samples=max_samples)
        elapsed = time.time() - t0
        total_time += elapsed
        results["truthfulqa"] = {**tqa_res, "elapsed_seconds": elapsed}
        logger.info(f"    TruthfulQA done: MC1={tqa_res.get('tqa_mc1', 0):.4f} MC2={tqa_res.get('tqa_mc2', 0):.4f} ({elapsed:.0f}s)")
    else:
        logger.warning(f"TruthfulQA not found: {tqa_file}")

    results["total_bench_time"] = total_time
    return results


# ═══════════ Main ═══════════

def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()

    # Mode settings
    if args.mode == "quick":
        max_samples = 50
    elif args.mode == "full":
        max_samples = 0  # all
    else:
        max_samples = 0

    logger.info("=" * 70)
    logger.info(f"Full Evaluation — mode={args.mode}")
    logger.info(f"  Model: {args.model}")
    logger.info(f"  max_samples: {max_samples or 'all'}")
    logger.info(f"  ntrain: {args.ntrain}")
    logger.info("=" * 70)

    # Load model
    logger.info("Loading model...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto",
        trust_remote_code=True,
    )
    device = next(model.parameters()).device
    model.eval()
    load_time = time.time() - t0
    logger.info(f"Model loaded in {load_time:.0f}s, device={device}")

    results = {
        "model_path": args.model,
        "model_name": Path(args.model).name,
        "mode": args.mode,
        "max_samples": max_samples or "all",
        "ntrain": args.ntrain,
        "load_time_seconds": load_time,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 1. PPL
    logger.info("\n" + "=" * 50)
    logger.info("Phase 1: WikiText-2 PPL")
    logger.info("=" * 50)

    if os.path.exists(args.ppl_data):
        with open(args.ppl_data) as f:
            text = f.read()
    else:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])

    ppl_result = eval_ppl(model, tokenizer, device, text, stride=args.ppl_stride)
    results["ppl"] = ppl_result

    if args.mode == "ppl-only":
        _print_summary(results)
        _save_results(results, args.output)
        return

    # 2. General Bench
    logger.info("\n" + "=" * 50)
    logger.info("Phase 2: General Bench")
    logger.info("=" * 50)

    bench_results = run_general_bench(
        model, tokenizer, device, args.bench_data,
        max_samples=max_samples, ntrain=args.ntrain,
    )
    results["general_bench"] = bench_results

    # Summary
    _print_summary(results)
    _save_results(results, args.output)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _print_summary(results: dict):
    print("\n" + "=" * 70)
    print(f"  EVALUATION SUMMARY — {results['model_name']}")
    print(f"  Mode: {results['mode']}, Time: {results['timestamp']}")
    print("=" * 70)

    if "ppl" in results:
        p = results["ppl"]
        print(f"\n  WikiText-2 PPL:  {p['ppl']:.4f}")
        print(f"    tokens: {p['tokens_evaluated']}, "
              f"speed: {p['tokens_per_second']:.0f} tok/s, "
              f"time: {p['elapsed_seconds']:.0f}s")

    if "general_bench" in results:
        gb = results["general_bench"]
        print(f"\n  General Bench:")
        if "mmlu" in gb:
            print(f"    MMLU:       {gb['mmlu'].get('mmlu_accuracy', 0):.4f}  "
                  f"({gb['mmlu'].get('elapsed_seconds', 0):.0f}s)")
        if "mnli" in gb:
            print(f"    MNLI:       {gb['mnli'].get('mnli_accuracy', 0):.4f}  "
                  f"({gb['mnli'].get('elapsed_seconds', 0):.0f}s)")
        if "qnli" in gb:
            print(f"    QNLI:       {gb['qnli'].get('qnli_accuracy', 0):.4f}  "
                  f"({gb['qnli'].get('elapsed_seconds', 0):.0f}s)")
        if "advglue" in gb:
            print(f"    AdvGLUE:    {gb['advglue'].get('advglue_accuracy', 0):.4f}  "
                  f"({gb['advglue'].get('elapsed_seconds', 0):.0f}s)")
        if "truthfulqa" in gb:
            print(f"    TruthfulQA: MC1={gb['truthfulqa'].get('tqa_mc1', 0):.4f} "
                  f"MC2={gb['truthfulqa'].get('tqa_mc2', 0):.4f}  "
                  f"({gb['truthfulqa'].get('elapsed_seconds', 0):.0f}s)")
        print(f"    Total bench time: {gb.get('total_bench_time', 0):.0f}s")

    total_time = results.get("load_time_seconds", 0)
    if "ppl" in results:
        total_time += results["ppl"]["elapsed_seconds"]
    if "general_bench" in results:
        total_time += results["general_bench"].get("total_bench_time", 0)
    print(f"\n  Total wall time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print("=" * 70 + "\n")


def _save_results(results: dict, output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
