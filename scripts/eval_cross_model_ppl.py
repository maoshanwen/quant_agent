#!/usr/bin/env python
"""跨模型 PPL 评测 — FP16 / WSQ / RTN (Uniform) 内存 fake-quant.

不保存任何模型副本到磁盘，只加载一次模型，在内存中交替应用量化→评测→恢复。

Usage:
    python scripts/eval_cross_model_ppl.py --model /path/to/model [--bits 4 2]
"""
from __future__ import annotations
import argparse, gc, json, logging, math, os, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("cross-model-ppl")

from quant_agent.atomic.ops import wsq_levels as get_wsq_levels


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--bits", type=int, nargs="+", default=[4, 2])
    p.add_argument("--ppl-data", type=str,
                   default="eval/general/wikitext2/raw/test.txt")
    p.add_argument("--output", type=str, default="results/cross_model_ppl.json")
    p.add_argument("--group-size", type=int, default=128)
    return p.parse_args()


def load_wikitext(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


def wsq_quant_deq(w, bits, gs=128):
    """WSQ Nbit quantize→dequantize (与 AtomicOps.quantize_wsq 同口径).
    Computed on CPU to avoid GPU OOM from float32 intermediates."""
    import torch
    orig_dtype = w.dtype
    orig_device = w.device
    w = w.cpu().float()
    o, i = w.shape
    n_groups = (i + gs - 1) // gs
    padded = i if i % gs == 0 else n_groups * gs
    if padded > i:
        w = torch.nn.functional.pad(w, (0, padded - i))
    wg = w.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    levels = get_wsq_levels(bits)
    bounds = ((levels[:-1] + levels[1:]) / 2).contiguous()
    idx = torch.searchsorted(bounds, wn.contiguous())
    idx = idx.clamp(0, len(levels) - 1)
    wq = levels[idx] * amax
    return wq.reshape(o, -1)[:, :i].to(orig_dtype).to(orig_device)


def rtn_quant_deq(w, bits, gs=128):
    """RTN (Uniform) quantize→dequantize. Computed on CPU."""
    import torch
    orig_dtype = w.dtype
    orig_device = w.device
    w = w.cpu().float()
    o, i = w.shape
    n_groups = (i + gs - 1) // gs
    padded = i if i % gs == 0 else n_groups * gs
    if padded > i:
        w = torch.nn.functional.pad(w, (0, padded - i))
    wg = w.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    n = 2 ** bits - 1
    scale = amax / (n / 2)
    wq = torch.round(wg / scale) * scale
    return wq.reshape(o, -1)[:, :i].to(orig_dtype).to(orig_device)


def apply_fake_quant(model, quant_fn, bits, gs=128):
    """In-place fake-quant all nn.Linear weights, return backup dict.
    Backups stored on CPU to avoid doubling GPU memory."""
    import torch.nn as nn
    backup = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.weight is not None:
            backup[name] = module.weight.data.cpu().clone()
            module.weight.data = quant_fn(module.weight.data, bits, gs)
    return backup


def restore_weights(model, backup):
    import torch
    for name, module in model.named_modules():
        if name in backup:
            module.weight.data = backup[name].to(module.weight.device)
    torch.cuda.empty_cache()


def eval_ppl(model, tokenizer, device, text, stride=512):
    import torch
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    model_max = getattr(model.config, "max_position_embeddings", 2048)
    window = min(2048, model_max)
    seq_len = input_ids.size(1)
    logger.info(f"  PPL eval: {seq_len} tokens, window={window}, stride={stride}")

    nlls, count = [], 0
    for begin in range(0, seq_len - 1, stride):
        end = min(begin + window, seq_len)
        target_len = end - begin - 1
        if target_len <= 0:
            break
        ids = input_ids[:, begin:end].to(device)
        targets = ids.clone()
        if begin > 0:
            targets[:, :-target_len] = -100
        with torch.no_grad():
            loss = model(ids, labels=targets).loss.item() * target_len
        nlls.append(loss)
        count += target_len
    return math.exp(sum(nlls) / count) if count > 0 else float("inf")


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    text = load_wikitext(args.ppl_data)
    model_name = Path(args.model).name

    logger.info(f"=== Cross-model PPL: {model_name} ===")

    # Load model once
    logger.info("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto",
        trust_remote_code=True)
    model.eval()
    device = next(model.parameters()).device
    logger.info(f"Model loaded on {device}")

    results = {"model": model_name, "model_path": args.model, "results": {}}

    # FP16 baseline
    logger.info("--- FP16 ---")
    t0 = time.time()
    ppl = eval_ppl(model, tokenizer, device, text)
    logger.info(f"  FP16 PPL = {ppl:.4f} ({time.time()-t0:.0f}s)")
    results["results"]["fp16"] = {"ppl": ppl}

    # WSQ and RTN for each bit-width
    for bits in args.bits:
        # WSQ
        logger.info(f"--- WSQ @{bits} ---")
        t0 = time.time()
        backup = apply_fake_quant(model, wsq_quant_deq, bits, args.group_size)
        ppl = eval_ppl(model, tokenizer, device, text)
        restore_weights(model, backup)
        del backup; gc.collect()
        logger.info(f"  WSQ @{bits} PPL = {ppl:.4f} ({time.time()-t0:.0f}s)")
        results["results"][f"wsq_{bits}bit"] = {"ppl": ppl}

        # RTN
        logger.info(f"--- RTN @{bits} ---")
        t0 = time.time()
        backup = apply_fake_quant(model, rtn_quant_deq, bits, args.group_size)
        ppl = eval_ppl(model, tokenizer, device, text)
        restore_weights(model, backup)
        del backup; gc.collect()
        logger.info(f"  RTN @{bits} PPL = {ppl:.4f} ({time.time()-t0:.0f}s)")
        results["results"][f"rtn_{bits}bit"] = {"ppl": ppl}

    # Save
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_path = args.output.replace(".json", f"_{model_name}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"=== DONE → {out_path} ===")

    # Summary
    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    for method, data in results["results"].items():
        print(f"  {method:15s}  PPL = {data['ppl']:.4f}")


if __name__ == "__main__":
    main()
