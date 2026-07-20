#!/usr/bin/env python
"""只量化前 2 层, 对比不同量化方案的 PPL 影响.

保持 layers 2-39 为 FP16, 隔离前 2 层的量化方法差异.

方案:
  1. FP16 (baseline)
  2. RTN symmetric 4bit gs=128
  3. RTN asymmetric 4bit gs=128 (模拟 AWQ 的 zero_point 效果)
  4. RTN sym 4bit + sparse outlier p=0.1% (按误差排序)
  5. RTN sym 4bit + sparse outlier p=0.5%
  6. RTN sym 4bit + sparse outlier p=1.0%

Usage:
    python scripts/compare_2layer_sparse.py \
        --model /path/to/fp16_model \
        --layers 0 1
"""

from __future__ import annotations

import argparse
import copy
import gc
import logging
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("compare_2layer")


# ─── quantization primitives ───

def quantize_sym(w, bits=4, gs=128):
    """Symmetric RTN → dequantized weight."""
    out_f, in_f = w.shape
    pad = (gs - in_f % gs) % gs
    w_work = F.pad(w, (0, pad)) if pad else w
    n_groups = w_work.shape[1] // gs
    w_g = w_work.reshape(out_f, n_groups, gs)
    qmax = (1 << (bits - 1)) - 1
    amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / qmax
    q = (w_g / scale).round().clamp(-qmax - 1, qmax)
    return (q * scale).reshape(out_f, -1)[:, :in_f]


def quantize_asym(w, bits=4, gs=128):
    """Asymmetric RTN (with zero_point) → dequantized weight."""
    out_f, in_f = w.shape
    pad = (gs - in_f % gs) % gs
    w_work = F.pad(w, (0, pad)) if pad else w
    n_groups = w_work.shape[1] // gs
    w_g = w_work.reshape(out_f, n_groups, gs)
    qmax = (1 << bits) - 1
    w_min = w_g.amin(dim=-1, keepdim=True)
    w_max = w_g.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / qmax).clamp(min=1e-8)
    zero = (-w_min / scale).round()
    q = (w_g / scale + zero).round().clamp(0, qmax)
    return ((q - zero) * scale).reshape(out_f, -1)[:, :in_f]


def quantize_sparse_outlier(w, bits=4, gs=128, outlier_pct=0.1):
    """Symmetric 4bit + sparse outlier correction (by quantization error)."""
    out_f, in_f = w.shape

    # step 1: standard quantize to find per-element error
    w_q = quantize_sym(w, bits, gs)
    error = (w - w_q).abs()

    # step 2: find top-p% elements by error magnitude
    n_outliers = max(1, int(out_f * in_f * outlier_pct / 100.0))
    threshold = torch.topk(error.reshape(-1), n_outliers).values[-1].item()
    mask = error >= threshold

    # step 3: zero out outliers and re-quantize (tighter scale)
    w_clean = w.clone()
    w_clean[mask] = 0.0
    w_q_clean = quantize_sym(w_clean, bits, gs)

    # step 4: restore outliers with original FP16 values
    w_result = w_q_clean.clone()
    w_result[mask] = w[mask]

    n_actual = mask.sum().item()
    return w_result, n_actual


def quantize_asym_sparse_outlier(w, bits=4, gs=128, outlier_pct=0.1):
    """Asymmetric 4bit + sparse outlier correction (by quantization error)."""
    out_f, in_f = w.shape

    w_q = quantize_asym(w, bits, gs)
    error = (w - w_q).abs()

    n_outliers = max(1, int(out_f * in_f * outlier_pct / 100.0))
    threshold = torch.topk(error.reshape(-1), n_outliers).values[-1].item()
    mask = error >= threshold

    w_clean = w.clone()
    w_clean[mask] = 0.0
    w_q_clean = quantize_asym(w_clean, bits, gs)

    w_result = w_q_clean.clone()
    w_result[mask] = w[mask]

    n_actual = mask.sum().item()
    return w_result, n_actual


# ─── effective bits calculation ───

def compute_bits_sym(out_f, in_f, gs=128):
    n_groups = math.ceil(in_f / gs)
    weight_bits = out_f * in_f * 4
    scale_bits = out_f * n_groups * 16
    return (weight_bits + scale_bits) / (out_f * in_f)


def compute_bits_asym(out_f, in_f, gs=128):
    n_groups = math.ceil(in_f / gs)
    weight_bits = out_f * in_f * 4
    scale_bits = out_f * n_groups * 16
    zero_bits = out_f * n_groups * 4
    return (weight_bits + scale_bits + zero_bits) / (out_f * in_f)


def compute_bits_sparse(out_f, in_f, gs=128, n_outliers=0):
    base = compute_bits_sym(out_f, in_f, gs)
    outlier_bits = n_outliers * 23  # 7bit offset + 16bit value
    return base + outlier_bits / (out_f * in_f)


# ─── PPL evaluation ───

def eval_ppl(model, tokenizer, device, text, stride=512):
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    window = min(2048, getattr(model.config, "max_position_embeddings", 2048))
    seq_len = input_ids.size(1)
    logger.info(f"PPL eval: {seq_len} tokens, window={window}, stride={stride}")

    nlls, count = [], 0
    for begin in range(0, seq_len - 1, stride):
        end = min(begin + window, seq_len)
        tgt_len = end - begin - 1
        if tgt_len <= 0:
            break
        ids = input_ids[:, begin:end].to(device)
        targets = ids.clone()
        if begin > 0:
            targets[:, :-tgt_len] = -100
        with torch.no_grad():
            loss = model(ids, labels=targets).loss.item()
        nlls.append(loss * tgt_len)
        count += tgt_len

    return math.exp(sum(nlls) / count) if count else float("inf")


# ─── main ───

def apply_method_to_layers(model_orig, layer_indices, method, tokenizer, device,
                           wikitext, gs=128):
    """Apply a quantization method to specified layers, eval PPL."""
    model = copy.deepcopy(model_orig)

    total_outliers = 0
    total_params = 0
    total_bits_weighted = 0.0

    modules_list = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]

    for li in layer_indices:
        layer = model.model.layers[li]
        for mod_name in modules_list:
            parts = mod_name.split(".")
            mod = layer
            for p in parts:
                mod = getattr(mod, p)

            w = mod.weight.data.float()
            out_f, in_f = w.shape
            params = out_f * in_f

            if method == "fp16":
                bits = 16.0
                # no change
            elif method == "sym4":
                w_q = quantize_sym(w, 4, gs)
                mod.weight.data = w_q.half()
                bits = compute_bits_sym(out_f, in_f, gs)
            elif method == "asym4":
                w_q = quantize_asym(w, 4, gs)
                mod.weight.data = w_q.half()
                bits = compute_bits_asym(out_f, in_f, gs)
            elif method.startswith("asym_sparse"):
                pct = float(method.split("_")[2])
                w_q, n_out = quantize_asym_sparse_outlier(w, 4, gs, pct)
                mod.weight.data = w_q.half()
                total_outliers += n_out
                bits = compute_bits_asym(out_f, in_f, gs) + n_out * 23.0 / (out_f * in_f)
            elif method.startswith("sparse"):
                pct = float(method.split("_")[1])
                w_q, n_out = quantize_sparse_outlier(w, 4, gs, pct)
                mod.weight.data = w_q.half()
                total_outliers += n_out
                bits = compute_bits_sparse(out_f, in_f, gs, n_out)
            else:
                bits = 16.0

            total_params += params
            total_bits_weighted += params * bits

    avg_bits = total_bits_weighted / total_params if total_params else 16.0

    if torch.cuda.is_available():
        model = model.to(device)
    model.eval()

    ppl = eval_ppl(model, tokenizer, device, wikitext)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ppl, avg_bits, total_outliers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--ppl-data", type=str,
                        default="eval/general/wikitext2/raw/test.txt")
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()

    # load wikitext
    if os.path.exists(args.ppl_data):
        with open(args.ppl_data, "r") as f:
            wikitext = f.read()
    else:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        wikitext = "\n\n".join(ds["text"])
    logger.info(f"WikiText-2: {len(wikitext)} chars")

    # load model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    logger.info(f"Loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model_orig = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    layers_str = ",".join(str(l) for l in args.layers)
    methods = [
        ("fp16", "FP16 (no quant)"),
        ("sym4", "RTN sym 4bit"),
        ("asym4", "RTN asym 4bit (zero_point)"),
        ("sparse_0.1", "Sym + sparse p=0.1%"),
        ("sparse_0.5", "Sym + sparse p=0.5%"),
        ("sparse_1.0", "Sym + sparse p=1.0%"),
        ("asym_sparse_0.1", "Asym + sparse p=0.1%"),
        ("asym_sparse_0.5", "Asym + sparse p=0.5%"),
        ("asym_sparse_1.0", "Asym + sparse p=1.0%"),
    ]

    results = []
    for method_key, method_name in methods:
        logger.info(f"=== {method_name} (layers {layers_str}) ===")
        t0 = time.time()
        ppl, bits, n_out = apply_method_to_layers(
            model_orig, args.layers, method_key, tokenizer, device,
            wikitext, args.group_size)
        elapsed = time.time() - t0
        results.append({
            "method": method_name, "ppl": ppl, "bits": bits,
            "n_outliers": n_out, "elapsed": elapsed,
        })
        logger.info(f"  PPL={ppl:.4f}  bits={bits:.4f}  "
                    f"outliers={n_out}  ({elapsed:.0f}s)")

    del model_orig
    gc.collect()

    # summary
    fp16_ppl = results[0]["ppl"]
    print(f"\n{'='*85}")
    print(f"2-Layer Quantization Comparison (only layers {layers_str} quantized, rest FP16)")
    print(f"{'='*85}")
    print(f"  {'Method':<35} {'PPL':>8} {'ΔPPL':>8} {'bits':>7} {'outliers':>9}")
    print(f"{'─'*85}")
    for r in results:
        delta = r["ppl"] - fp16_ppl
        delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        out_str = str(r["n_outliers"]) if r["n_outliers"] else "—"
        print(f"  {r['method']:<35} {r['ppl']:>8.4f} {delta_str:>8} "
              f"{r['bits']:>7.4f} {out_str:>9}")
    print(f"{'='*85}")
    print()


if __name__ == "__main__":
    main()
