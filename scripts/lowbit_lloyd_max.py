#!/usr/bin/env python
"""§6.1: Low-bit Lloyd-Max vs Uniform quantitative comparison.

Compute Lloyd-Max optimal levels for 2-bit (4 levels) and 3-bit (8 levels)
under N(0,1) assumption, then compare PPL with Uniform RTN at same bit-widths.

Usage:
    python scripts/lowbit_lloyd_max.py --model /path/to/model --layers 0 1 2 3 4 5 6 7 8 9
"""
from __future__ import annotations
import argparse, copy, gc, logging, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
import numpy as np

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("lowbit_lmq")

MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
           "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


# ═══════════ Lloyd-Max solver for N(0,1) ═══════════

def lloyd_max_gaussian(n_levels, n_iter=200):
    """Compute Lloyd-Max optimal quantization levels for N(0,1).

    Returns levels and boundaries, normalized to [-1, 1] by amax.
    """
    from scipy.stats import norm
    from scipy.integrate import quad

    # Initial: uniform levels
    levels = np.linspace(-3, 3, n_levels)

    for _ in range(n_iter):
        # Optimal boundaries: midpoints
        bounds = (levels[:-1] + levels[1:]) / 2
        bounds = np.concatenate([[-np.inf], bounds, [np.inf]])

        # Optimal levels: conditional means (centroids)
        new_levels = []
        for k in range(n_levels):
            lo, hi = bounds[k], bounds[k+1]
            # E[w | lo <= w < hi] for N(0,1)
            num, _ = quad(lambda x: x * norm.pdf(x), lo, hi)
            den, _ = quad(lambda x: norm.pdf(x), lo, hi)
            if den > 1e-12:
                new_levels.append(num / den)
            else:
                new_levels.append((lo + hi) / 2)
        levels = np.array(new_levels)

    # Final boundaries
    bounds = (levels[:-1] + levels[1:]) / 2
    bounds = np.concatenate([[-np.inf], bounds, [np.inf]])

    # Normalize to [-1, 1] by max absolute level
    amax = max(abs(levels[0]), abs(levels[-1]))
    levels_norm = levels / amax
    bounds_norm = np.clip(bounds / amax, -1.0, 1.0)

    return levels_norm, bounds_norm[1:-1]  # exclude ±inf boundaries


# ═══════════ Quantization functions ═══════════

def _pad_group(w, gs):
    o, i = w.shape
    pad = (gs - i % gs) % gs
    return (F.pad(w, (0, pad)) if pad else w, o, i)


def rtn_uniform(w, n_bits, gs=128):
    """Symmetric uniform quantization at given bit-width."""
    n_levels = 2 ** n_bits
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    # Map to [-n_levels/2, n_levels/2-1] range
    half = n_levels / 2
    q = (wg / amax * half).round().clamp(-half, half - 1)
    return (q / half * amax).reshape(o, -1)[:, :i]


def rtn_lloyd_max(w, levels, bounds, gs=128):
    """Non-uniform quantization using Lloyd-Max levels."""
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax  # normalized to [-1, 1]

    levels_t = torch.tensor(levels, dtype=wn.dtype, device=wn.device)
    bounds_t = torch.tensor(bounds, dtype=wn.dtype, device=wn.device)

    idx = torch.searchsorted(bounds_t, wn)
    idx = idx.clamp(0, len(levels) - 1)

    return (levels_t[idx] * amax).reshape(o, -1)[:, :i]


# ═══════════ PPL evaluation ═══════════

def eval_ppl(model, tokenizer, device, text, stride=512):
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    window = min(2048, getattr(model.config, "max_position_embeddings", 2048))
    seq_len = input_ids.size(1)
    nlls, count = [], 0
    for begin in range(0, seq_len - 1, stride):
        end = min(begin + window, seq_len)
        tgt_len = end - begin - 1
        if tgt_len <= 0: break
        ids = input_ids[:, begin:end].to(device)
        targets = ids.clone()
        if begin > 0: targets[:, :-tgt_len] = -100
        with torch.no_grad():
            loss = model(ids, labels=targets).loss.item()
        nlls.append(loss * tgt_len)
        count += tgt_len
    return math.exp(sum(nlls) / count) if count else float("inf")


def get_module(layer, mod_name):
    parts = mod_name.split(".")
    mod = layer
    for p in parts:
        mod = getattr(mod, p)
    return mod


# ═══════════ Main ═══════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--ppl-data", type=str,
                        default="eval/general/wikitext2/raw/test.txt")
    parser.add_argument("--output", type=str,
                        default="results/lowbit_lloyd_max.json")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Load data
    if os.path.exists(args.ppl_data):
        with open(args.ppl_data) as f:
            text = f.read()
    else:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])

    # Load model
    logger.info(f"Loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model_orig = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gs = args.group_size

    # Pre-compute Lloyd-Max levels
    lm_2bit_levels, lm_2bit_bounds = lloyd_max_gaussian(4)   # 2-bit = 4 levels
    lm_3bit_levels, lm_3bit_bounds = lloyd_max_gaussian(8)   # 3-bit = 8 levels

    logger.info(f"2-bit Lloyd-Max levels: {lm_2bit_levels}")
    logger.info(f"3-bit Lloyd-Max levels: {lm_3bit_levels}")

    # Methods: (name, n_bits, mode)
    methods = [
        ("FP16",         16, "fp16"),
        ("Uniform 3-bit", 3, "uniform"),
        ("LM-Q 3-bit",    3, "lloyd_max"),
        ("Uniform 2-bit", 2, "uniform"),
        ("LM-Q 2-bit",    2, "lloyd_max"),
    ]

    results = []

    for method_name, n_bits, mode in methods:
        logger.info(f"\n>>> {method_name}")
        t0 = time.time()
        m = copy.deepcopy(model_orig)

        if mode != "fp16":
            if n_bits == 3:
                levels, bounds = lm_3bit_levels, lm_3bit_bounds
            else:
                levels, bounds = lm_2bit_levels, lm_2bit_bounds

            for li in args.layers:
                layer = m.model.layers[li]
                for mn in MODULES:
                    mod = get_module(layer, mn)
                    w = mod.weight.data.float()

                    if mode == "uniform":
                        w_q = rtn_uniform(w, n_bits, gs)
                    else:
                        w_q = rtn_lloyd_max(w, levels, bounds, gs)

                    mod.weight.data = w_q.half()
                logger.info(f"  layer {li} quantized")

        quant_time = time.time() - t0

        # Eval PPL
        m = m.to(device)
        m.eval()
        t1 = time.time()
        ppl = eval_ppl(m, tokenizer, device, text)
        ppl_time = time.time() - t1

        results.append({
            "name": method_name, "ppl": ppl, "bits": n_bits, "mode": mode,
            "q_time": quant_time, "ppl_time": ppl_time,
        })
        logger.info(f"  PPL={ppl:.4f} ({quant_time:.0f}s quant + {ppl_time:.0f}s eval)")

        del m; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Summary
    del model_orig; gc.collect()
    fp16_ppl = results[0]["ppl"]

    print(f"\n{'='*80}")
    print(f"Low-bit Lloyd-Max vs Uniform — Qwen3-14B, layers {args.layers}")
    print(f"{'='*80}")
    print(f"  {'Method':<20} {'PPL':>10} {'ΔPPL':>10} {'bits':>5}")
    print(f"  {'-'*50}")
    for r in results:
        delta = r["ppl"] - fp16_ppl
        ds = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        print(f"  {r['name']:<20} {r['ppl']:10.4f} {ds:>10} {r['bits']:5}")

    # Comparison
    res = {r["name"]: r for r in results}
    print(f"\n  === Lloyd-Max vs Uniform ===")
    for bits in [3, 2]:
        uni = res[f"Uniform {bits}-bit"]["ppl"]
        lm = res[f"LM-Q {bits}-bit"]["ppl"]
        print(f"  {bits}-bit: Uniform={uni:.4f}, Lloyd-Max={lm:.4f}, "
              f"Δ={uni-lm:+.4f} ({'LM wins' if lm < uni else 'Uniform wins'})")

    # Save
    import json
    output = {
        "experiment": "lowbit_lloyd_max",
        "model": args.model,
        "layers": args.layers,
        "group_size": gs,
        "lm_2bit_levels": lm_2bit_levels.tolist(),
        "lm_3bit_levels": lm_3bit_levels.tolist(),
        "results": results,
        "fp16_ppl": fp16_ppl,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Saved to {args.output}")
    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()
