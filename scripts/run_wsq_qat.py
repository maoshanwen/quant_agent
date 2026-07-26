#!/usr/bin/env python3
"""WSQ LoRA-QAT: fake-quantize (STE) -> QAT (general[+task]) -> faithful in-memory eval.

流程:
  1. 加载 FP16 base;把目标 Linear 换成 WSQFakeQuantLinear @ target bits(WSQ Lloyd-Max)。
  2. [Task0 诊断] LoRA=0 时前向 == 纯 WSQ,先测一遍 "pre-QAT" WikiText PPL:
       - 若六位数 -> 是量化本身太狠(QAT 正是解药);
       - 若正常 -> 说明已存 wsq2 部署崩溃是 packed 打包 bug(另修)。
  3. 冻结基座 + 只训 LoRA(STE 直通),分阶段:general(救通用)-> task(SimuHome 自适应)。
  4. 忠实评测:WSQFakeQuantLinear + 训练好的 LoRA == 部署数值,直接算 WikiText PPL。

注: MMLU / SimuHome accuracy 走导出后的 run_comprehensive_eval.py;本脚本聚焦低比特 PPL 恢复。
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_wsq_qat")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WSQ LoRA-QAT pipeline")
    p.add_argument("--model", required=True, help="FP16 base model path")
    p.add_argument("--bits", type=int, default=2, help="target WSQ bits (2/3/4)")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--rot-vq", action="store_true",
                   help="use rotation+VQ base (RotVQFakeQuantLinear) instead of scalar WSQ")
    p.add_argument("--vq-dim", type=int, default=4, help="VQ codebook vector dim (rot-vq)")
    p.add_argument("--seed", type=int, default=0, help="Hadamard rotation / k-means seed")
    p.add_argument("--stages", type=str, default="general",
                   help="comma separated: general,simuhome,matplot,chinatravel")
    p.add_argument("--general-data", type=str,
                   default=str(ROOT / "eval/general/wikitext2/raw"))
    p.add_argument("--task-data", type=str,
                   default=str(ROOT / "eval/edge_task/SimuHome/data/benchmark"))
    p.add_argument("--matplot-data", type=str,
                   default=str(ROOT / "eval/edge_task/MatPlotAgent/benchmark_data"))
    p.add_argument("--chinatravel-data", type=str,
                   default=str(ROOT / "eval/edge_task/eval_stratified/chinatravel"))
    p.add_argument("--matplot-fp16-results", type=str, default=None,
                   help="FP16 matplot_results.json path for reference code training")
    p.add_argument("--chinatravel-fp16-results", type=str, default=None,
                   help="FP16 chinatravel_results.json path for reference plan training")
    p.add_argument("--general-samples", type=int, default=2000)
    p.add_argument("--task-samples", type=int, default=2000)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--ppl-data", type=str,
                   default=str(ROOT / "eval/general/wikitext2/raw/test.txt"))
    p.add_argument("--result-file", type=str, default=None)
    p.add_argument("--save-merged", type=str, default=None,
                   help="optional: merge LoRA into base and save FP model here")
    p.add_argument("--smoke", action="store_true",
                   help="smoke test: tiny samples + max_steps=10 to verify STE/mem")
    return p.parse_args()


def eval_ppl(model, tokenizer, device, text: str, stride: int = 512) -> float:
    """WikiText-2 sliding-window PPL (window=2048, stride=512), unified protocol."""
    import torch

    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    model_max = getattr(model.config, "max_position_embeddings", 2048)
    window_size = min(2048, model_max)
    seq_len = input_ids.size(1)
    logger.info(f"PPL eval: {seq_len} tokens, window={window_size}, stride={stride}")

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
    import torch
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


def main() -> None:
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, Trainer as HFTrainer,
    )
    from quant_agent.config.schema import TrainingConfig
    from quant_agent.executor.qat_linear import (
        replace_linears_with_qat, replace_linears_with_rotvq_qat,
        freeze_base_train_lora, merge_and_restore_linears,
    )
    from quant_agent.data.quant_task_train import (
        load_general_texts, load_simuhome_texts,
        load_matplot_texts, load_chinatravel_texts,
    )

    args = parse_args()
    if args.smoke:
        args.general_samples = args.task_samples = 32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]

    result = {
        "model": args.model, "method": "wsq_rotvq_qat" if args.rot_vq else "wsq_qat",
        "bits": args.bits,
        "group_size": args.group_size, "stages": stages,
        "rot_vq": args.rot_vq, "vq_dim": args.vq_dim if args.rot_vq else None,
        "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        "max_seq_len": args.max_seq_len,
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading FP16 base: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.config.use_cache = False

    cfg = TrainingConfig(
        strategy="qat", qat_target_bits=args.bits,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        max_seq_len=args.max_seq_len,
    )
    if args.rot_vq:
        n = replace_linears_with_rotvq_qat(
            model, args.bits, args.vq_dim, cfg,
            group_size=args.group_size, seed=args.seed,
        )
        logger.info(f"Replaced {n} Linear -> RotVQFakeQuantLinear @ {args.bits}bit d={args.vq_dim}")
    else:
        n = replace_linears_with_qat(model, None, cfg)  # plan=None -> 全层 target-bits WSQ
        logger.info(f"Replaced {n} Linear -> WSQFakeQuantLinear @ {args.bits}bit")
    result["n_replaced"] = n

    wikitext_test = None
    if os.path.exists(args.ppl_data):
        with open(args.ppl_data, encoding="utf-8") as f:
            wikitext_test = f.read()

    # ---- Task 0 诊断 / pre-QAT baseline (LoRA=0 == 纯 WSQ) ----
    if wikitext_test:
        model.eval()
        ppl0 = eval_ppl(model, tokenizer, device, wikitext_test)
        logger.info(f"[pre-QAT] WSQ {args.bits}bit simulated PPL = {ppl0:.4f}")
        result["ppl_pre_qat"] = ppl0

    freeze_base_train_lora(model)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # ---- 分阶段 LoRA-QAT ----
    for stage in stages:
        if stage == "general":
            gcfg = TrainingConfig(
                data_source="general", general_data_path=args.general_data,
                max_train_samples=args.general_samples, max_seq_len=args.max_seq_len,
            )
            texts = load_general_texts(gcfg, tokenizer=tokenizer)
        elif stage == "task" or stage == "simuhome":
            texts = load_simuhome_texts(
                args.task_data, max_samples=args.task_samples, tokenizer=tokenizer,
            )
        elif stage == "matplot":
            texts = load_matplot_texts(
                args.matplot_data, max_samples=args.task_samples,
                fp16_results_path=args.matplot_fp16_results, tokenizer=tokenizer,
            )
        elif stage == "chinatravel":
            texts = load_chinatravel_texts(
                args.chinatravel_data, max_samples=args.task_samples,
                fp16_results_path=args.chinatravel_fp16_results, tokenizer=tokenizer,
            )
        else:
            logger.warning(f"unknown stage '{stage}', skip")
            continue
        if not texts:
            logger.warning(f"stage {stage}: no training data, skip")
            continue

        ds = build_dataset(texts, tokenizer, args.max_seq_len)
        targs = TrainingArguments(
            output_dir=f"./results/qat_tmp_{args.bits}bit_{stage}",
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
        note = ""
        if args.smoke:
            targs.max_steps = 10
            note = " (smoke max_steps=10)"
        logger.info(f"=== QAT stage={stage} samples={len(texts)}{note} ===")
        model.config.use_cache = False
        trainer = HFTrainer(model=model, args=targs, train_dataset=ds)
        t0 = time.time()
        trainer.train()
        result.setdefault("stage_times", {})[stage] = round(time.time() - t0, 1)
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            logger.info(f"[peak-mem] {stage}: {peak_gb:.2f} GiB")
            result.setdefault("peak_mem_gb", {})[stage] = round(peak_gb, 2)

    # ---- 忠实评测 (WSQFakeQuantLinear + 训练好的 LoRA) ----
    if wikitext_test:
        model.eval()
        ppl1 = eval_ppl(model, tokenizer, device, wikitext_test)
        logger.info(f"[post-QAT] WSQ {args.bits}bit + LoRA PPL = {ppl1:.4f}")
        result["ppl_post_qat"] = ppl1

    if args.save_merged:
        merge_and_restore_linears(model)
        os.makedirs(args.save_merged, exist_ok=True)
        model.save_pretrained(args.save_merged)
        tokenizer.save_pretrained(args.save_merged)
        logger.info(f"Merged FP model saved -> {args.save_merged}")

    rf = args.result_file or f"./results/wsq{args.bits}_qat_ppl.json"
    os.makedirs(os.path.dirname(rf) or ".", exist_ok=True)
    with open(rf, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved -> {rf}")
    print("WSQ_QAT_DONE", json.dumps(
        {k: result.get(k) for k in ("bits", "ppl_pre_qat", "ppl_post_qat")}
    ))


if __name__ == "__main__":
    main()
