#!/usr/bin/env python3
"""E-P5: LoRA placement ablation — 诊断定位 vs 随机放置 vs 全层.

支撑论文声明: "compensators are deployed specifically on diagnosis-identified
jump layers". 三臂除 LoRA 可训练层集合外完全一致 (数据/步数/lr/seed).

用法 (n1):
    # Step 1: 诊断 (逐层激活误差 + IQR 跳变集合 + pre-QAT PPL)
    python scripts/exp_lora_placement.py --mode diagnose --model <fp16>

    # Step 2: 三臂并行 (各占一张卡)
    python scripts/exp_lora_placement.py --mode train --arm jump   --model <fp16>
    python scripts/exp_lora_placement.py --mode train --arm random --model <fp16>
    python scripts/exp_lora_placement.py --mode train --arm all    --model <fp16>
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("exp_lora_placement")

OUT_DIR = ROOT / "results" / "exp_lora_placement"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["diagnose", "train"], required=True)
    p.add_argument("--arm", choices=["jump", "random", "all"], default=None)
    p.add_argument("--model", required=True, help="FP16 base model path")
    p.add_argument("--bits", type=int, default=2)
    p.add_argument("--vq-dim", type=int, default=8)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0, help="rot/k-means seed")
    p.add_argument("--random-seed", type=int, default=42,
                   help="random-arm layer sampling seed")
    p.add_argument("--general-data", type=str,
                   default=str(ROOT / "eval/general/wikitext2/raw"))
    p.add_argument("--ppl-data", type=str,
                   default=str(ROOT / "eval/general/wikitext2/raw/test.txt"))
    p.add_argument("--calib-data", type=str,
                   default=str(ROOT / "eval/general/wikitext2/raw/train.txt"))
    p.add_argument("--general-samples", type=int, default=2000)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--calib-chunks", type=int, default=8)
    p.add_argument("--calib-chunk-len", type=int, default=1024)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------- shared utils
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


def build_dataset(texts, tokenizer, max_len):
    import torch
    from torch.utils.data import Dataset

    class TextDS(Dataset):
        def __init__(self):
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


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.config.use_cache = False
    return model, tokenizer


def replace_rotvq(model, args):
    from quant_agent.config.schema import TrainingConfig
    from quant_agent.executor.qat_linear import replace_linears_with_rotvq_qat

    cfg = TrainingConfig(
        strategy="qat", qat_target_bits=args.bits,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        max_seq_len=args.max_seq_len,
    )
    n = replace_linears_with_rotvq_qat(
        model, args.bits, args.vq_dim, cfg,
        group_size=args.group_size, seed=args.seed,
    )
    logger.info(f"Replaced {n} Linear -> RotVQFakeQuantLinear "
                f"@{args.bits}bit d={args.vq_dim}")
    return n


def calib_hidden_states(model, tokenizer, device, args):
    """Return list[chunk] of per-layer hidden states (cpu float32)."""
    import torch

    with open(args.calib_data, encoding="utf-8") as f:
        text = f.read()
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    chunks = []
    for c in range(args.calib_chunks):
        s = c * args.calib_chunk_len
        e = s + args.calib_chunk_len
        if e > ids.size(1):
            break
        chunk_ids = ids[:, s:e].to(device)
        with torch.no_grad():
            out = model(chunk_ids, output_hidden_states=True)
        # hidden_states: tuple(L+1) of [1, T, H]; drop embedding layer [0]
        hs = [h.detach().float().cpu() for h in out.hidden_states[1:]]
        chunks.append(hs)
    return chunks


# ------------------------------------------------------------------- diagnose
def run_diagnose(args):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model(args)

    logger.info("[diagnose] FP16 forward on calib chunks ...")
    hs_fp = calib_hidden_states(model, tokenizer, device, args)

    logger.info("[diagnose] replacing with rot+VQ fake-quant base ...")
    replace_rotvq(model, args)
    model.eval()

    logger.info("[diagnose] fake-quant forward on calib chunks ...")
    hs_q = calib_hidden_states(model, tokenizer, device, args)

    n_layers = len(hs_fp[0])
    errors = []
    for l in range(n_layers):
        num = sum(float(torch.norm(q[l] - f[l])) for f, q in zip(hs_fp, hs_q))
        den = sum(float(torch.norm(f[l])) for f, _ in zip(hs_fp, hs_q))
        errors.append(num / max(den, 1e-12))

    # Tukey IQR rule (same as paper §3.1)
    import statistics
    sorted_e = sorted(errors)
    q1 = sorted_e[int(0.25 * (n_layers - 1))]
    q3 = sorted_e[int(0.75 * (n_layers - 1))]
    iqr = q3 - q1
    threshold = q3 + 1.5 * iqr
    jump_layers = [l for l, e in enumerate(errors) if e > threshold]
    logger.info(f"[diagnose] layer errors: {['%.4f' % e for e in errors]}")
    logger.info(f"[diagnose] Q1={q1:.4f} Q3={q3:.4f} thr={threshold:.4f} "
                f"jump_layers={jump_layers}")

    result = {
        "model": args.model, "bits": args.bits, "vq_dim": args.vq_dim,
        "group_size": args.group_size, "seed": args.seed,
        "calib": {"path": args.calib_data, "chunks": args.calib_chunks,
                  "chunk_len": args.calib_chunk_len, "split": "train"},
        "layer_errors": errors,
        "iqr": {"q1": q1, "q3": q3, "threshold": threshold},
        "jump_layers": jump_layers,
        "n_layers": n_layers,
        "detect_method": "tukey_iqr_1.5",
    }

    # static baseline PPL (LoRA=0 == pure quantized model)
    if os.path.exists(args.ppl_data) and not args.smoke:
        with open(args.ppl_data, encoding="utf-8") as f:
            test_text = f.read()
        ppl0 = eval_ppl(model, tokenizer, device, test_text)
        logger.info(f"[diagnose] static (pre-QAT) PPL = {ppl0:.4f}")
        result["ppl_static"] = ppl0

    out = OUT_DIR / "diagnosis.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info(f"[diagnose] saved -> {out}")
    print("DIAGNOSE_DONE", json.dumps(
        {"jump_layers": jump_layers, "ppl_static": result.get("ppl_static")}))


# ---------------------------------------------------------------------- train
def select_layers(arm: str, jump_layers: list[int], n_layers: int,
                  random_seed: int) -> list[int]:
    if arm == "all":
        return list(range(n_layers))
    if arm == "jump":
        return sorted(jump_layers)
    if arm == "random":
        pool = sorted(set(range(n_layers)) - set(jump_layers))
        rng = random.Random(random_seed)
        return sorted(rng.sample(pool, len(jump_layers)))
    raise ValueError(arm)


def freeze_lora_outside(model, allowed: set[int]) -> tuple[int, int]:
    """After freeze_base_train_lora, disable LoRA grads outside allowed layers."""
    from quant_agent.executor.qat_linear import _get_decoder_layers

    decoder_layers = _get_decoder_layers(model)
    trainable = 0
    for idx, layer in enumerate(decoder_layers):
        for name, p in layer.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                p.requires_grad = idx in allowed
                if p.requires_grad:
                    trainable += p.numel()
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"selective LoRA: trainable={trainable} "
                f"({100 * trainable / max(total, 1):.4f}%) layers={sorted(allowed)}")
    return trainable, total


def run_train(args):
    import torch
    from transformers import TrainingArguments, Trainer as HFTrainer
    from quant_agent.config.schema import TrainingConfig
    from quant_agent.executor.qat_linear import freeze_base_train_lora
    from quant_agent.data.quant_task_train import load_general_texts

    assert args.arm, "--arm required in train mode"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    diag_path = OUT_DIR / "diagnosis.json"
    with open(diag_path, encoding="utf-8") as f:
        diag = json.load(f)
    jump_layers = diag["jump_layers"]
    n_layers = diag["n_layers"]
    if not jump_layers:
        logger.error("diagnosis found no jump layers — abort honestly")
        sys.exit(3)

    allowed = select_layers(args.arm, jump_layers, n_layers, args.random_seed)
    logger.info(f"[{args.arm}] allowed LoRA layers ({len(allowed)}): {allowed}")

    model, tokenizer = load_model(args)
    replace_rotvq(model, args)

    freeze_base_train_lora(model)
    trainable, total = freeze_lora_outside(model, set(allowed))
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    gcfg = TrainingConfig(
        data_source="general", general_data_path=args.general_data,
        max_train_samples=args.general_samples, max_seq_len=args.max_seq_len,
    )
    texts = load_general_texts(gcfg, tokenizer=tokenizer)
    if args.smoke:
        texts = texts[:32]
    ds = build_dataset(texts, tokenizer, args.max_seq_len)

    targs = TrainingArguments(
        output_dir=str(OUT_DIR / f"tmp_{args.arm}"),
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
    if args.smoke:
        targs.max_steps = 10

    model.config.use_cache = False
    trainer = HFTrainer(model=model, args=targs, train_dataset=ds)
    t0 = time.time()
    trainer.train()
    train_time = round(time.time() - t0, 1)
    logger.info(f"[{args.arm}] train done in {train_time}s")

    model.eval()
    ppl_post = None
    if os.path.exists(args.ppl_data) and not args.smoke:
        with open(args.ppl_data, encoding="utf-8") as f:
            test_text = f.read()
        ppl_post = eval_ppl(model, tokenizer, device, test_text)
        logger.info(f"[{args.arm}] post-QAT PPL = {ppl_post:.4f}")

    result = {
        "arm": args.arm, "model": args.model,
        "bits": args.bits, "vq_dim": args.vq_dim,
        "jump_layers": jump_layers,
        "allowed_layers": allowed,
        "n_allowed": len(allowed),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / max(total, 1), 4),
        "budget": {
            "general_samples": args.general_samples, "epochs": args.epochs,
            "batch_size": args.batch_size, "grad_accum": args.grad_accum,
            "lr": args.lr, "max_seq_len": args.max_seq_len,
            "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        },
        "random_seed": args.random_seed if args.arm == "random" else None,
        "train_time_s": train_time,
        "ppl_post": ppl_post,
        "ppl_static_ref": diag.get("ppl_static"),
    }
    out = OUT_DIR / f"arm_{args.arm}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info(f"[{args.arm}] saved -> {out}")
    print("ARM_DONE", json.dumps(
        {"arm": args.arm, "n_allowed": len(allowed), "ppl_post": ppl_post}))


def main():
    args = parse_args()
    if args.mode == "diagnose":
        run_diagnose(args)
    else:
        run_train(args)


if __name__ == "__main__":
    main()
