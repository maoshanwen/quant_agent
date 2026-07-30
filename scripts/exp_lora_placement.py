#!/usr/bin/env python3
"""E-P5: LoRA Placement Ablation — diagnosis-driven vs random vs all layers.

支撑论文声明: "compensators are deployed specifically on diagnosis-identified
jump layers"——证明诊断模块不是装饰性的。

两阶段执行:
  Phase 1 (diagnose): 加载 FP16 → 捕获逐层激活 → 应用 RotVQ@2bit d=8 →
    捕获量化激活 → 计算逐层相对激活误差 → Tukey IQR → 跳变层集合 J
  Phase 2 (train): 加载 FP16 → 应用 RotVQ → 选择性启用 LoRA →
    WikiText-2 general QAT → 评测 PPL

三臂:
  jump   : LoRA 仅在 J 层可训
  random : LoRA 在 J 的补集中均匀抽 |J| 层 (seed=42)
  all    : LoRA 在全部层可训 (= 纯 QAT 对照)

用法:
  # Phase 1: 诊断 (单 GPU)
  CUDA_VISIBLE_DEVICES=0 python scripts/exp_lora_placement.py \
      --phase diagnose --model /path/to/Qwen3-14B \
      --diagnosis-file results/exp_lora_placement/diagnosis.json

  # Phase 2: 训练 (3 GPU 并行)
  CUDA_VISIBLE_DEVICES=0 python scripts/exp_lora_placement.py \
      --phase train --arm jump --model /path/to/Qwen3-14B \
      --diagnosis-file results/exp_lora_placement/diagnosis.json \
      --result-file results/exp_lora_placement/arm_jump.json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("exp_lora_placement")


# ── 共用工具 (与 run_wsq_qat.py 一致) ──────────────────────────────

def eval_ppl(model, tokenizer, device, text: str, stride: int = 512) -> float:
    """WikiText-2 sliding-window PPL (window=2048, stride=512)."""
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


# ── 选择性 LoRA 冻结 ────────────────────────────────────────────────

def _get_decoder_layers(model):
    from quant_agent.executor.qat_linear import _get_decoder_layers as _gdl
    return _gdl(model)


def freeze_base_train_lora_selective(model, trainable_layer_indices: set[int]):
    """Freeze everything except LoRA adapters on specified decoder layers.

    Returns (trainable_params, total_params).
    """
    for param in model.parameters():
        param.requires_grad = False

    decoder_layers = _get_decoder_layers(model)
    trainable = 0
    for layer_idx, layer in enumerate(decoder_layers):
        if layer_idx not in trainable_layer_indices:
            continue
        for name, param in layer.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.requires_grad = True
                trainable += param.numel()

    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "freeze_base_train_lora_selective: trainable=%d / total=%d (%.4f%%), "
        "layers=%d/%d",
        trainable, total, 100 * trainable / max(total, 1),
        len(trainable_layer_indices), len(decoder_layers),
    )
    return trainable, total


# ── Phase 1: 诊断 ───────────────────────────────────────────────────

def run_diagnosis(args) -> None:
    """逐层相对激活误差诊断 + Tukey IQR 跳变检测."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from quant_agent.executor.qat_linear import (
        replace_linears_with_rotvq_qat, save_rotvq_weights,
    )
    from quant_agent.config.schema import TrainingConfig

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载校准文本 (WikiText-2 train, 前 8×1024 tokens)
    with open(args.calib_data, encoding="utf-8") as f:
        calib_text = f.read()
    tokens = tokenizer(calib_text, return_tensors="pt")["input_ids"][0]
    max_calib = 8 * 1024
    if tokens.size(0) > max_calib:
        tokens = tokens[:max_calib]
    logger.info(f"Calibration: {tokens.size(0)} tokens from {args.calib_data}")

    # 加载 FP16 模型
    logger.info(f"Loading FP16 model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.eval()

    chunk_size = 1024
    n_chunks = (tokens.size(0) + chunk_size - 1) // chunk_size

    # 捕获 FP16 逐层 hidden states (存 CPU)
    fp_hidden_states: list[list[torch.Tensor]] = []  # [chunk][layer]
    with torch.no_grad():
        for ci, start in enumerate(range(0, tokens.size(0), chunk_size)):
            end = min(start + chunk_size, tokens.size(0))
            input_ids = tokens[start:end].unsqueeze(0).to(model.device)
            out = model(input_ids, output_hidden_states=True)
            fp_hidden_states.append([hs.cpu() for hs in out.hidden_states])
            del out
            logger.info(f"FP16 chunk {ci+1}/{n_chunks}")

    n_layers_plus_1 = len(fp_hidden_states[0])  # embedding + n_layers
    n_decoder_layers = n_layers_plus_1 - 1
    logger.info(f"Model has {n_decoder_layers} decoder layers")

    # 应用 RotVQ @2-bit d=8
    cfg = TrainingConfig(
        strategy="qat", qat_target_bits=args.bits,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        max_seq_len=chunk_size,
    )
    n_replaced = replace_linears_with_rotvq_qat(
        model, args.bits, args.vq_dim, cfg,
        group_size=128, seed=0, iters=args.kmeans_iters,
    )
    logger.info(f"Replaced {n_replaced} Linear -> RotVQFakeQuantLinear @ {args.bits}bit d={args.vq_dim}")

    # 保存 RotVQ 权重缓存 (供训练阶段使用, 避免重复计算 k-means)
    save_rotvq_weights(model, args.rotvq_cache)
    logger.info(f"RotVQ weights cached -> {args.rotvq_cache}")

    model.eval()

    # 捕获 RotVQ hidden states, 计算逐层误差
    fp_norm_sq = [0.0] * n_layers_plus_1
    diff_norm_sq = [0.0] * n_layers_plus_1

    with torch.no_grad():
        for ci, start in enumerate(range(0, tokens.size(0), chunk_size)):
            end = min(start + chunk_size, tokens.size(0))
            input_ids = tokens[start:end].unsqueeze(0).to(model.device)
            out = model(input_ids, output_hidden_states=True)

            for li in range(n_layers_plus_1):
                q_hs = out.hidden_states[li].cpu()
                fp_hs = fp_hidden_states[ci][li]
                min_len = min(q_hs.size(1), fp_hs.size(1))
                q_hs = q_hs[:, :min_len]
                fp_hs = fp_hs[:, :min_len]
                fp_norm_sq[li] += (fp_hs.float() ** 2).sum().item()
                diff_norm_sq[li] += ((q_hs.float() - fp_hs.float()) ** 2).sum().item()

            del out
            logger.info(f"RotVQ chunk {ci+1}/{n_chunks}")

    # 释放 FP16 缓存
    del fp_hidden_states

    # 计算逐层相对激活误差 (跳过 layer 0 = embedding)
    per_layer_errors = []
    for l in range(1, n_layers_plus_1):
        if fp_norm_sq[l] > 0:
            e = math.sqrt(diff_norm_sq[l] / fp_norm_sq[l])
        else:
            e = float("inf")
        per_layer_errors.append({"layer": l - 1, "error": e})
        logger.info(f"  Layer {l-1:2d}: relative activation error = {e:.6f}")

    errors = [e["error"] for e in per_layer_errors]
    errors_arr = np.array(errors)

    # Tukey IQR: Q3 + 1.5×IQR
    q1, q3 = np.percentile(errors_arr, [25, 75])
    iqr = q3 - q1
    threshold = q3 + 1.5 * iqr
    jump_layers = [int(e["layer"]) for e in per_layer_errors if e["error"] > threshold]

    logger.info(f"IQR: Q1={q1:.6f}, Q3={q3:.6f}, IQR={iqr:.6f}, threshold={threshold:.6f}")
    logger.info(f"Jump layers ({len(jump_layers)}): {jump_layers}")

    # Fallback: top-k layers by error when IQR finds nothing
    top_k = args.top_k
    sorted_by_error = sorted(per_layer_errors, key=lambda x: x["error"], reverse=True)
    top_k_layers = [int(e["layer"]) for e in sorted_by_error[:top_k]]
    logger.info(f"Top-{top_k} layers by error: {top_k_layers}")

    # 保存诊断结果
    result = {
        "model": args.model,
        "bits": args.bits,
        "vq_dim": args.vq_dim,
        "calib_tokens": int(tokens.size(0)),
        "n_decoder_layers": n_decoder_layers,
        "per_layer_errors": per_layer_errors,
        "iqr": {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "threshold": float(threshold)},
        "jump_layer_ids": jump_layers,
        "n_jump_layers": len(jump_layers),
        "top_k_layer_ids": top_k_layers,
        "top_k": top_k,
        "selected_layers": jump_layers if jump_layers else top_k_layers,
        "selection_method": "iqr" if jump_layers else f"top-{top_k}",
    }

    os.makedirs(os.path.dirname(args.diagnosis_file) or ".", exist_ok=True)
    with open(args.diagnosis_file, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Diagnosis saved -> {args.diagnosis_file}")
    print("EP5_DIAGNOSE_DONE", json.dumps({"n_jump": len(jump_layers), "jump_layers": jump_layers}))


# ── Phase 2: 训练 ───────────────────────────────────────────────────

def train_arm(args, jump_layers: list[int]) -> None:
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, Trainer as HFTrainer,
    )
    from quant_agent.executor.qat_linear import (
        replace_linears_with_rotvq_qat, load_rotvq_weights,
    )
    from quant_agent.config.schema import TrainingConfig
    from quant_agent.data.quant_task_train import load_general_texts

    n_total = args.n_layers  # 40 for Qwen3-14B

    # 确定可训练层
    if args.arm == "jump":
        trainable_layers = set(jump_layers)
    elif args.arm == "random":
        complement = sorted(set(range(n_total)) - set(jump_layers))
        rng = random.Random(42)
        trainable_layers = set(rng.sample(complement, len(jump_layers)))
    elif args.arm == "all":
        trainable_layers = set(range(n_total))
    else:
        raise ValueError(f"Unknown arm: {args.arm}")

    logger.info(f"Arm '{args.arm}': trainable layers = {sorted(trainable_layers)} ({len(trainable_layers)} layers)")

    # 加载模型
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading FP16 model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.config.use_cache = False

    # 应用 RotVQ @2-bit d=8 (使用缓存的权重, 避免重复 k-means)
    cfg = TrainingConfig(
        strategy="qat", qat_target_bits=args.bits,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
        max_seq_len=args.max_seq_len,
    )
    precomputed_w = None
    if os.path.exists(args.rotvq_cache):
        logger.info(f"Loading cached RotVQ weights from {args.rotvq_cache}")
        precomputed_w = load_rotvq_weights(args.rotvq_cache)
    else:
        logger.warning(f"RotVQ cache not found at {args.rotvq_cache}, computing from scratch")

    n_replaced = replace_linears_with_rotvq_qat(
        model, args.bits, args.vq_dim, cfg,
        group_size=128, seed=0,
        iters=args.kmeans_iters,
        precomputed_weights=precomputed_w,
    )
    logger.info(f"Replaced {n_replaced} Linear -> RotVQFakeQuantLinear @ {args.bits}bit d={args.vq_dim}")

    result = {
        "arm": args.arm,
        "model": args.model,
        "bits": args.bits,
        "vq_dim": args.vq_dim,
        "trainable_layers": sorted(trainable_layers),
        "n_trainable_layers": len(trainable_layers),
        "n_replaced": n_replaced,
    }

    # Pre-QAT PPL (LoRA=0 == 纯 RotVQ)
    wikitext_test = None
    if os.path.exists(args.ppl_data):
        with open(args.ppl_data, encoding="utf-8") as f:
            wikitext_test = f.read()

    if wikitext_test:
        model.eval()
        ppl0 = eval_ppl(model, tokenizer, "cuda", wikitext_test)
        logger.info(f"[pre-QAT] RotVQ {args.bits}bit d={args.vq_dim} PPL = {ppl0:.4f}")
        result["ppl_pre_qat"] = ppl0
    else:
        logger.warning(f"PPL data not found: {args.ppl_data}")

    # 选择性启用 LoRA
    trainable_params, total_params = freeze_base_train_lora_selective(model, trainable_layers)
    result["trainable_params"] = trainable_params
    result["total_params"] = total_params
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    # 加载训练数据
    gcfg = TrainingConfig(
        data_source="general", general_data_path=args.general_data,
        max_train_samples=args.general_samples, max_seq_len=args.max_seq_len,
    )
    texts = load_general_texts(gcfg, tokenizer=tokenizer)
    if not texts:
        logger.error("No training data loaded!")
        return
    ds = build_dataset(texts, tokenizer, args.max_seq_len)
    logger.info(f"Training data: {len(texts)} samples")

    # 训练
    targs = TrainingArguments(
        output_dir=f"./results/qat_tmp_{args.bits}bit_ep5_{args.arm}",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, warmup_ratio=0.05,
        logging_steps=5, save_strategy="no",
        bf16=True, fp16=False, optim="paged_adamw_8bit",
        max_grad_norm=0.3, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        label_names=["labels"], report_to=[],
        seed=42,
    )
    logger.info(f"=== QAT arm={args.arm} samples={len(texts)} lr={args.lr} ===")
    model.config.use_cache = False
    trainer = HFTrainer(model=model, args=targs, train_dataset=ds)
    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0
    result["train_time_s"] = round(train_time, 1)

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        logger.info(f"[peak-mem] {args.arm}: {peak_gb:.2f} GiB")
        result["peak_mem_gb"] = round(peak_gb, 2)

    # Post-QAT PPL
    if wikitext_test:
        model.eval()
        ppl1 = eval_ppl(model, tokenizer, "cuda", wikitext_test)
        logger.info(f"[post-QAT] RotVQ {args.bits}bit d={args.vq_dim} + LoRA({args.arm}) PPL = {ppl1:.4f}")
        result["ppl_post_qat"] = ppl1
        if "ppl_pre_qat" in result:
            result["ppl_improvement"] = result["ppl_pre_qat"] - ppl1

    # 保存
    os.makedirs(os.path.dirname(args.result_file) or ".", exist_ok=True)
    with open(args.result_file, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Result saved -> {args.result_file}")
    print("EP5_TRAIN_DONE", json.dumps({
        "arm": args.arm,
        "ppl_pre": result.get("ppl_pre_qat"),
        "ppl_post": result.get("ppl_post_qat"),
        "train_time_s": result.get("train_time_s"),
    }))


# ── CLI ─────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E-P5: LoRA Placement Ablation")
    p.add_argument("--phase", required=True, choices=["diagnose", "train"],
                   help="diagnose: find jump layers; train: train one arm")
    p.add_argument("--arm", choices=["jump", "random", "all"],
                   help="LoRA placement arm (train phase only)")
    p.add_argument("--model", required=True, help="FP16 base model path")
    p.add_argument("--bits", type=int, default=2)
    p.add_argument("--vq-dim", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=40,
                   help="number of decoder layers (40 for Qwen3-14B)")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    # 诊断
    p.add_argument("--calib-data", type=str,
                   default=str(ROOT / "eval/general/wikitext2/raw/train.txt"),
                   help="WikiText-2 train text for diagnosis calibration")
    # 训练
    p.add_argument("--general-data", type=str,
                   default=str(ROOT / "eval/general/wikitext2/raw"))
    p.add_argument("--general-samples", type=int, default=2000)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--ppl-data", type=str,
                   default=str(ROOT / "eval/general/wikitext2/raw/test.txt"))
    # 输出
    p.add_argument("--diagnosis-file", type=str,
                   default="results/exp_lora_placement/diagnosis.json")
    p.add_argument("--result-file", type=str,
                   default="results/exp_lora_placement/arm_all.json")
    p.add_argument("--rotvq-cache", type=str,
                   default="results/exp_lora_placement/rotvq_weights.pt",
                   help="Cache file for RotVQ dequantized weights")
    p.add_argument("--kmeans-iters", type=int, default=12,
                   help="k-means iterations for RotVQ (reduced from 12 for speed)")
    p.add_argument("--top-k", type=int, default=7,
                   help="Fallback: select top-k layers by error when IQR finds nothing")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.phase == "diagnose":
        run_diagnosis(args)
    elif args.phase == "train":
        if args.arm is None:
            logger.error("--arm required for train phase")
            sys.exit(1)
        # 加载诊断结果
        if not os.path.exists(args.diagnosis_file):
            logger.error(f"Diagnosis file not found: {args.diagnosis_file}")
            logger.error("Run --phase diagnose first.")
            sys.exit(1)
        with open(args.diagnosis_file) as f:
            diag = json.load(f)
        # Use IQR jump layers if found, otherwise fall back to top-k
        jump_layers = diag.get("selected_layers", diag.get("jump_layer_ids", []))
        method = diag.get("selection_method", "iqr")
        logger.info(f"Loaded diagnosis: {len(jump_layers)} layers = {jump_layers} (method={method})")
        train_arm(args, jump_layers)


if __name__ == "__main__":
    main()
