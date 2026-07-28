#!/usr/bin/env python3
"""数据量敏感性实验 v2：同一 bit 只加载一次模型+量化替换，循环不同数据量训练。

用法:
  # 2-bit d=8, 全部数据量
  python exp_data_sensitivity_v2.py --base /path/to/model --bit 2 --gpu 0

  # 3-bit d=5, 指定数据量
  python exp_data_sensitivity_v2.py --base /path/to/model --bit 3 --data-amounts 500 1000 --gpu 1
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer as HFTrainer

from quant_agent.config.schema import TrainingConfig
from quant_agent.executor.qat_linear import (
    replace_linears_with_rotvq_qat,
    freeze_base_train_lora,
)
from quant_agent.data.quant_task_train import load_general_texts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("data_sensitivity")


def eval_ppl(model, tokenizer, device, text: str, stride: int = 512) -> float:
    """WikiText-2 sliding-window PPL."""
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    model_max = getattr(model.config, "max_position_embeddings", 2048)
    window_size = min(2048, model_max)
    seq_len = input_ids.size(1)

    nlls, count = [], 0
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
            out = model(ids, labels=targets)
            nlls.append(out.loss.item() * target_len)
        count += target_len
    return math.exp(sum(nlls) / count) if count > 0 else float("inf")


def build_dataset(texts: list[str], tokenizer, max_len: int):
    from torch.utils.data import Dataset

    class TextDS(Dataset):
        def __init__(self) -> None:
            self.enc = []
            for t in texts:
                e = tokenizer(t, truncation=True, max_length=max_len,
                              padding="max_length", return_tensors="pt")
                self.enc.append({
                    "input_ids": e.input_ids.squeeze(0),
                    "attention_mask": e.attention_mask.squeeze(0),
                    "labels": e.input_ids.squeeze(0),
                })

        def __len__(self):
            return len(self.enc)

        def __getitem__(self, i):
            return self.enc[i]

    return TextDS()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="FP16 base model path")
    parser.add_argument("--bit", type=int, required=True, choices=[2, 3])
    parser.add_argument("--data-amounts", type=int, nargs="+", default=[500, 1000, 2000, 4000])
    parser.add_argument("--gpu", type=int, default=None, help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--output", default="results/data_sensitivity", help="Output dir")
    parser.add_argument("--general-data", default=str(ROOT / "eval/general/wikitext2/raw"))
    parser.add_argument("--ppl-data", default=str(ROOT / "eval/general/wikitext2/raw/test.txt"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # --- GPU ---
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bit = args.bit
    vq_dim = 8 if bit == 2 else 5  # 2-bit d=8, 3-bit d=5
    tag = f"bit{bit}_d{vq_dim}"

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"=== Data Sensitivity: {bit}-bit d={vq_dim}, amounts={args.data_amounts} ===")

    # ---- Step 1: Load model & tokenizer (once) ----
    logger.info(f"Loading FP16 base: {args.base}")
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.config.use_cache = False

    # ---- Step 2: Replace quantized layers (once) ----
    cfg = TrainingConfig(
        strategy="qat", qat_target_bits=bit,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        max_seq_len=args.max_seq_len,
    )
    n = replace_linears_with_rotvq_qat(
        model, bit, vq_dim, cfg,
        group_size=args.group_size, seed=args.seed,
    )
    logger.info(f"Replaced {n} Linear -> RotVQFakeQuantLinear @ {bit}bit d={vq_dim}")

    # ---- Step 3: Pre-QAT baseline PPL (once, no LoRA) ----
    wikitext_test = ""
    if os.path.exists(args.ppl_data):
        with open(args.ppl_data, encoding="utf-8") as f:
            wikitext_test = f.read()

    ppl_pre_qat = None
    if wikitext_test:
        model.eval()
        ppl_pre_qat = eval_ppl(model, tokenizer, device, wikitext_test)
        logger.info(f"[pre-QAT] {bit}bit d={vq_dim} PPL = {ppl_pre_qat:.4f}")

    # ---- Step 4: Freeze base, enable LoRA ----
    freeze_base_train_lora(model)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # ---- Step 5: Loop over data amounts ----
    results = {}
    for n_samples in args.data_amounts:
        tag_n = f"d{bit}_n{n_samples}"
        result_file = output_dir / f"{tag_n}_result.json"

        if result_file.exists():
            with open(result_file) as f:
                data = json.load(f)
            logger.info(f"[SKIP] {tag_n}: ppl={data.get('ppl_post_qat')}")
            results[n_samples] = data
            continue

        logger.info(f"\n=== QAT: {tag_n} (samples={n_samples}) ===")

        # Load data
        gcfg = TrainingConfig(
            data_source="general", general_data_path=args.general_data,
            max_train_samples=n_samples, max_seq_len=args.max_seq_len,
        )
        texts = load_general_texts(gcfg, tokenizer=tokenizer)
        if not texts:
            logger.warning(f"{tag_n}: no training data, skip")
            results[n_samples] = {"ppl_pre_qat": ppl_pre_qat, "ppl_post_qat": None, "status": "no_data"}
            continue

        ds = build_dataset(texts, tokenizer, args.max_seq_len)
        targs = TrainingArguments(
            output_dir=f"./results/qat_tmp_{tag_n}",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr, warmup_ratio=0.05,
            logging_steps=5, save_strategy="no",
            bf16=True, fp16=False, optim="paged_adamw_8bit",
            max_grad_norm=0.3, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            label_names=["labels"], report_to=[],
        )

        # Train
        model.config.use_cache = False
        trainer = HFTrainer(model=model, args=targs, train_dataset=ds)
        t0 = time.time()
        trainer.train()
        elapsed = time.time() - t0
        logger.info(f"[train] {tag_n}: {elapsed:.0f}s")

        # Post-QAT PPL
        ppl_post_qat = None
        if wikitext_test:
            model.eval()
            ppl_post_qat = eval_ppl(model, tokenizer, device, wikitext_test)
            logger.info(f"[post-QAT] {tag_n}: PPL={ppl_post_qat:.4f} (pre={ppl_pre_qat:.4f})")

        # Save per-task result
        entry = {
            "bit": bit, "vq_dim": vq_dim, "n_samples": n_samples,
            "ppl_pre_qat": ppl_pre_qat,
            "ppl_post_qat": ppl_post_qat,
            "train_time_s": round(elapsed, 1),
            "status": "ok",
        }
        with open(result_file, "w") as f:
            json.dump(entry, f, indent=2, ensure_ascii=False)
        results[n_samples] = entry

    # ---- Step 6: Summary ----
    logger.info(f"\n=== {tag} Done ===")
    for n_samples, entry in results.items():
        ppl = entry.get("ppl_post_qat")
        logger.info(f"  n={n_samples:5d}  pre={entry.get('ppl_pre_qat'):.4f}  post={ppl if ppl else 'N/A'}")

    summary_file = output_dir / f"{tag}_summary.json"
    with open(summary_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Summary saved -> {summary_file}")

    print("DONE", json.dumps({str(k): v.get("ppl_post_qat") for k, v in results.items()}))


if __name__ == "__main__":
    main()
