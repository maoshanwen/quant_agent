#!/usr/bin/env python
"""全模型 旋转 + d 维矢量码本(VQ, fake-quant, 存 FP16), 供通用评测.

对全部 40 层的 7 个 Linear 做 (§3.4 统一框架, 学习式格点变体):
  W@H^T -> per-group amax 归一化 -> d 维 k-means 码本(K=2^(bits*d)) -> deq@H.
索引 = bits/param, 与标量 WSQ 同预算; 码本全矩阵共享摊薄≈0; H 只存 seed.
产出标准 HF FP16 目录, 评测口径与 OmniQuant/QuIP# 一致.

Usage:
    python scripts/make_wsq_rot_vq_fakequant.py --model /path/to/qwen3_14B \
        --bits 2 --vq-dim 4 --output-dir /path/to/qwen3_14B_wsq2_rotvq_fq
"""
from __future__ import annotations
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from quant_agent.atomic.hadamard import random_hadamard_matrix

import logging
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("mk-rotvq")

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
        chunk = max(2048, (1 << 28) // max(K, 1))  # ~1GB cdist regardless of K (d=8 safe)
    a = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    for s in range(0, x.shape[0], chunk):
        a[s:s + chunk] = torch.cdist(x[s:s + chunk], C).argmin(1)
    return a


def _kmeans_fit(x, K, iters=12, seed=0, max_fit=0):
    if max_fit <= 0:
        max_fit = max(200000, K * 16)  # >=16 points/centroid, avoid degenerate large K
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
    ap.add_argument("--model", required=True)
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
    logger.info(f"Loading model: {args.model} | bits={args.bits} vq_dim={args.vq_dim} K={K}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)

    layers = model.model.layers
    n_layers = len(layers)
    logger.info(f"=== WSQ{args.bits}-rot-VQd{args.vq_dim} over {n_layers} layers x {len(MODULES)} ===")
    t0 = time.time(); n_done = 0
    for li in range(n_layers):
        layer = layers[li]
        for mn in MODULES:
            mod = _get_module(layer, mn)
            w = mod.weight.data.to(device).float()
            wq = vq_rot_deq(w, args.bits, args.vq_dim, gs, seed=args.seed,
                            iters=args.kmeans_iters)
            mod.weight.data = wq.half().cpu()
            n_done += 1
            del w, wq
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if (li + 1) % 4 == 0 or li == n_layers - 1:
            logger.info(f"  layer {li+1}/{n_layers} done ({n_done} modules, {time.time()-t0:.0f}s)")

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"Saving fake-quant FP16 model -> {args.output_dir}")
    model.save_pretrained(args.output_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model, trust_remote_code=True).save_pretrained(args.output_dir)
    logger.info(f"DONE -> {args.output_dir} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
