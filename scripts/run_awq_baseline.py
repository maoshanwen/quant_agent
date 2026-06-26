#!/usr/bin/env python
"""AWQ 4-bit baseline — 用于与 Atomic 量化对比.

使用 AutoAWQ 对模型做标准 W4G128 量化，然后用相同的
WikiText-2 滑动窗口 PPL 评测，确保与 run_e2e_ppl.py 结果可比。

Usage:
    # 标准运行 (量化 + 评测)
    python scripts/run_awq_baseline.py --model /path/to/model

    # 跳过量化，直接评测已有的 AWQ 模型
    python scripts/run_awq_baseline.py --model /path/to/model --eval-only --awq-dir /path/to/awq_model

    # 同时跑 FP16 baseline
    python scripts/run_awq_baseline.py --model /path/to/model --with-fp16

    # 指定 group_size
    python scripts/run_awq_baseline.py --model /path/to/model --group-size 64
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
logger = logging.getLogger("awq_baseline")


def parse_args():
    parser = argparse.ArgumentParser(description="AWQ 4-bit baseline")
    parser.add_argument("--model", type=str, required=True, help="FP16 模型路径")
    parser.add_argument("--awq-dir", type=str, default="", help="已有 AWQ 模型路径 (eval-only 模式)")
    parser.add_argument("--eval-only", action="store_true", help="跳过量化，直接评测")
    parser.add_argument("--with-fp16", action="store_true", help="同时评测 FP16 baseline")
    parser.add_argument("--bits", type=int, default=4, help="量化位宽")
    parser.add_argument("--group-size", type=int, default=128, help="量化 group size")
    parser.add_argument("--ppl-data", type=str, default="eval/general/wikitext2/raw/test.txt", help="WikiText-2 路径")
    parser.add_argument("--output", type=str, default="./results/awq_baseline_results.json", help="结果输出路径")
    return parser.parse_args()


def load_wikitext(path: str) -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    logger.info(f"Local file not found: {path}, trying HuggingFace Hub")
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


def eval_ppl(model, tokenizer, device, wikitext_text: str, stride: int = 512) -> float:
    """WikiText-2 PPL — 与 EvalRunner._eval_ppl 完全一致的滑动窗口实现."""
    import torch

    encodings = tokenizer(wikitext_text, return_tensors="pt")
    input_ids = encodings["input_ids"]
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
    logger.info(f"PPL (wikitext2): {ppl:.4f}")
    return ppl


def run_awq_quantize(model_path: str, bits: int, group_size: int, calib_text: str = "") -> str:
    """用 AutoAWQ 做标准量化."""
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer

    output_dir = str(Path(model_path).parent / f"{Path(model_path).name}_awq_w{bits}g{group_size}")

    logger.info(f"=== AWQ Quantization: W{bits}G{group_size} ===")
    logger.info(f"Loading model: {model_path}")

    model = AutoAWQForCausalLM.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    quant_config = {
        "zero_point": True,
        "q_group_size": group_size,
        "w_bit": bits,
        "version": "GEMM",
    }

    calib_data = None
    if calib_text:
        lines = [l.strip() for l in calib_text.split("\n") if len(l.strip()) > 100]
        calib_data = lines[:128]
        logger.info(f"Using local calibration data: {len(calib_data)} samples, avg len={sum(len(s) for s in calib_data)//max(len(calib_data),1)} chars")

    logger.info(f"Quantizing with config: {quant_config}")
    start_time = time.time()
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)
    elapsed = time.time() - start_time
    logger.info(f"Quantization done in {elapsed:.1f}s")

    logger.info(f"Saving to {output_dir}")
    model.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)

    return output_dir


def eval_awq_model(awq_dir: str, wikitext_text: str) -> float:
    """加载 AWQ 量化模型并评测 PPL."""
    import torch
    from awq import AutoAWQForCausalLM
    from transformers import AutoTokenizer

    logger.info(f"Loading AWQ model: {awq_dir}")
    model = AutoAWQForCausalLM.from_quantized(
        awq_dir, fuse_layers=False, trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(awq_dir, trust_remote_code=True)

    device = next(model.parameters()).device
    logger.info(f"AWQ model on device: {device}")

    model.eval()
    ppl = eval_ppl(model.model, tokenizer, device, wikitext_text)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ppl


def eval_fp16_model(model_path: str, wikitext_text: str) -> float:
    """加载 FP16 模型并评测 PPL."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"=== FP16 Baseline PPL ===")
    logger.info(f"Loading FP16 model: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto",
        trust_remote_code=True,
    )
    device = next(model.parameters()).device
    model.eval()

    ppl = eval_ppl(model, tokenizer, device, wikitext_text)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ppl


def main():
    args = parse_args()
    wikitext_text = load_wikitext(args.ppl_data)
    logger.info(f"WikiText-2 loaded: {len(wikitext_text)} chars")

    results = {
        "model": args.model,
        "method": "AWQ",
        "bits": args.bits,
        "group_size": args.group_size,
    }

    # FP16 baseline
    if args.with_fp16:
        results["fp16_ppl"] = eval_fp16_model(args.model, wikitext_text)

    # AWQ quantization
    if args.eval_only:
        awq_dir = args.awq_dir
        if not awq_dir:
            logger.error("--eval-only requires --awq-dir")
            sys.exit(1)
    else:
        start = time.time()
        awq_dir = run_awq_quantize(args.model, args.bits, args.group_size, calib_text=wikitext_text)
        results["quant_elapsed"] = time.time() - start

    results["awq_dir"] = awq_dir

    # Eval AWQ model
    results["awq_ppl"] = eval_awq_model(awq_dir, wikitext_text)

    # Summary
    print("\n" + "=" * 60)
    print(f"AWQ Baseline Results — W{args.bits}G{args.group_size}")
    print("=" * 60)
    if "fp16_ppl" in results:
        print(f"  FP16 PPL:  {results['fp16_ppl']:.4f}")
    print(f"  AWQ PPL:   {results['awq_ppl']:.4f}")
    if "fp16_ppl" in results and results["fp16_ppl"] > 0:
        delta = (results["awq_ppl"] - results["fp16_ppl"]) / results["fp16_ppl"] * 100
        print(f"  vs FP16:   +{delta:.2f}%")
    if "quant_elapsed" in results:
        print(f"  量化耗时:  {results['quant_elapsed']:.0f}s")
    print("=" * 60)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
