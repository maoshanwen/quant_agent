#!/usr/bin/env python
"""Create fake-quant model with LoRA delta: fake_quant(W) + LoRA.

This fixes the issue where make_wsq_rot_vq_fakequant.py on the merged model
learns a different codebook (from W+LoRA instead of W).

Approach:
  1. Load original FP16 model (W)
  2. Load merged model (W + LoRA)
  3. For each module:
     a. delta = merged_weight - original_weight  (LoRA delta)
     b. Apply Rot+VQ to original_weight → fake_quant(W)  (correct codebook from W)
     c. final = fake_quant(W) + delta
  4. Save as FP16 HF model

Usage:
    python scripts/make_fq_with_delta.py \
        --model /path/to/original_fp16 \
        --delta-model /path/to/merged_model \
        --bits 3 --vq-dim 5 \
        --output-dir /path/to/output_fq
"""
from __future__ import annotations
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from quant_agent.atomic.hadamard import random_hadamard_matrix

import logging
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("mk-fq-delta")

MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
           "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

_H_CACHE: dict = {}


def _hadamard(i, seed, device, dtype):
    key = (i, seed, device.type)
    H = _H_CACHE.get(key)
    if H is None:
        H = random_hadamard_matrix(i, seed=seed).to(device, dtype)
        _H_CACHE[key] = H
    return H


def _pad_group(w, gs):
    o, i = w.shape
    n_groups = (i + gs - 1) // gs
    padded = i if i % gs == 0 else n_groups * gs
    if padded > i:
        w = torch.nn.functional.pad(w, (0, padded - i))
    return w, o, i


def _assign(x, C, chunk=0):
    K = C.shape[0]
    if chunk <= 0:
        chunk = max(2048, (1 << 28) // max(K, 1))
    a = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    for s in range(0, x.shape[0], chunk):
        a[s:s + chunk] = torch.cdist(x[s:s + chunk], C).argmin(1)
    return a


def _kmeans_fit(x, K, iters=12, seed=0, max_fit=0):
    if max_fit <= 0:
        max_fit = max(200000, K * 16)
    N, d = x.shape
    g = torch.Generator(device=x.device); g.manual_seed(seed)
    xf = x[torch.randperm(N, generator=g, device=x.device)[:max_fit]] if N > max_fit else x
    C = xf[torch.randperm(xf.shape[0], generator=g, device=x.device)[:K]].clone()
    for _ in range(iters):
        a = _assign(xf, C)
        C_new = torch.zeros_like(C)
        cnt = torch.zeros(K, device=x.device, dtype=C.dtype)
        C_new.index_add_(0, a, xf)
        cnt.index_add_(0, a, torch.ones(xf.shape[0], device=x.device, dtype=C.dtype))
        mask = cnt > 0
        C_new[mask] = C_new[mask] / cnt[mask].unsqueeze(1)
        C_new[~mask] = C[~mask]
        C = C_new
    return C


def vq_rot_deq(w, bits, d, gs=128, seed=0, iters=12):
    """Apply rotation + VQ fake-quantization to weight w, return dequantized weight."""
    w = w.float(); o0, i0 = w.shape
    H = _hadamard(i0, seed, w.device, w.dtype)
    w = w @ H.t()
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    flat = wn.reshape(-1)
    npad = (d - flat.numel() % d) % d
    if npad:
        flat = torch.nn.functional.pad(flat, (0, npad))
    vecs = flat.reshape(-1, d)
    K = 1 << (bits * d)
    C = _kmeans_fit(vecs, K, iters=iters, seed=seed)
    a = _assign(vecs, C)
    q = C[a].reshape(-1)
    if npad:
        q = q[:-npad]
    wn_q = q.reshape(o, -1, gs)
    return ((wn_q * amax).reshape(o, -1)[:, :i] @ H).contiguous()


def _get_module(layer, name):
    mod = layer
    for p in name.split("."):
        mod = getattr(mod, p)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Original FP16 model path")
    ap.add_argument("--delta-model", required=True, help="Merged model path (FP16 + LoRA)")
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--vq-dim", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kmeans-iters", type=int, default=12)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    gs = args.group_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = 1 << (args.bits * args.vq_dim)
    logger.info(f"Loading original model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)

    logger.info(f"Loading delta (merged) model: {args.delta_model}")
    delta_model = AutoModelForCausalLM.from_pretrained(
        args.delta_model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)

    layers = model.model.layers
    delta_layers = delta_model.model.layers
    n_layers = len(layers)
    logger.info(f"=== FQ+Delta: bits={args.bits} vq_dim={args.vq_dim} K={K} | {n_layers} layers x {len(MODULES)} ===")
    t0 = time.time(); n_done = 0
    for li in range(n_layers):
        layer = layers[li]
        delta_layer = delta_layers[li]
        for mn in MODULES:
            mod = _get_module(layer, mn)
            dmod = _get_module(delta_layer, mn)
            w_orig = mod.weight.data.to(device).float()
            w_merged = dmod.weight.data.to(device).float()
            delta = w_merged - w_orig  # LoRA delta
            wq = vq_rot_deq(w_orig, args.bits, args.vq_dim, gs, seed=args.seed,
                            iters=args.kmeans_iters)
            final = wq + delta  # fake_quant(W) + LoRA
            mod.weight.data = final.half().cpu()
            n_done += 1
            del w_orig, w_merged, delta, wq, final
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if (li + 1) % 4 == 0 or li == n_layers - 1:
            logger.info(f"  layer {li+1}/{n_layers} done ({n_done} modules, {time.time()-t0:.0f}s)")

    # Free delta model memory
    del delta_model

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"Saving fake-quant+delta FP16 model -> {args.output_dir}")
    model.save_pretrained(args.output_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model, trust_remote_code=True).save_pretrained(args.output_dir)
    logger.info(f"DONE -> {args.output_dir} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
