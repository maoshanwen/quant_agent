#!/usr/bin/env python
"""最小验证: 旋转 + d 维矢量码本(VQ) 能否比标量旋转更接近 FP16 (2bit 预算).

对应 §3.4 统一框架: W_hat = T^{-1}(Q_Lambda(T(W))),
  T = T_幅值(per-group amax 归一化) ∘ T_几何(Hadamard 旋转 H),
  Q_Lambda = d 维格点/码本 (此处用学习式 k-means 码本, 逼近 E8 的可学习变体).

比特预算对齐: 码本大小 K = 2^(bits*d) -> 索引 log2(K)/d = bits/param, 与标量 WSQ 同.
码本存储 K*d*16bit 全矩阵共享, 摊薄 ≈0 (见 §3.4.7 参数账).

Usage:
    python scripts/verify_rotation_vq_wsq2.py --model /path/to/qwen3_14B \
        --bits 2 --vq-dim 4 --layers 0 1 2 3 --output results/rotation_vq_wsq2.json
"""
from __future__ import annotations
import argparse, copy, gc, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np

from quant_agent.atomic.ops import wsq_levels
from quant_agent.atomic.hadamard import random_hadamard_matrix

import logging
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("rot-vq")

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


def _normalize(w, gs):
    """per-group amax 归一化, 返回 (wn[o,ng,gs], amax[o,ng,1], o, i)."""
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    return wg / amax, amax, o, i


def wsq_scalar_deq(w, bits, gs=128):
    """标量 WSQ 重建 (1D 格点, §3.4.4 口径)."""
    w = w.float()
    wn, amax, o, i = _normalize(w, gs)
    levels = wsq_levels(bits).to(w.device)
    bounds = ((levels[:-1] + levels[1:]) / 2).contiguous()
    idx = torch.searchsorted(bounds, wn.contiguous())
    return (levels[idx] * amax).reshape(o, -1)[:, :i]


def _kmeans_fit(x, K, iters=12, seed=0, max_fit=200000):
    """在子样本上拟合 K 个质心. x: [N, d] -> C: [K, d]."""
    N, d = x.shape
    g = torch.Generator(device=x.device); g.manual_seed(seed)
    if N > max_fit:
        sel = torch.randperm(N, generator=g, device=x.device)[:max_fit]
        xf = x[sel]
    else:
        xf = x
    init = torch.randperm(xf.shape[0], generator=g, device=x.device)[:K]
    C = xf[init].clone()
    for _ in range(iters):
        a = _assign(xf, C)
        C_new = torch.zeros_like(C)
        cnt = torch.zeros(K, device=x.device, dtype=C.dtype)
        C_new.index_add_(0, a, xf)
        cnt.index_add_(0, a, torch.ones(xf.shape[0], device=x.device, dtype=C.dtype))
        mask = cnt > 0
        C_new[mask] = C_new[mask] / cnt[mask].unsqueeze(1)
        C_new[~mask] = C[~mask]  # keep empty clusters
        C = C_new
    return C


def _assign(x, C, chunk=1 << 20):
    """最近质心索引, 分块省显存. x:[N,d] C:[K,d] -> [N]."""
    a = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    for s in range(0, x.shape[0], chunk):
        xi = x[s:s + chunk]
        a[s:s + chunk] = torch.cdist(xi, C).argmin(1)
    return a


def vq_deq(w, bits, d, gs=128, seed=0, iters=12):
    """d 维矢量码本重建 (归一化空间内 k-means, K=2^(bits*d))."""
    w = w.float()
    wn, amax, o, i = _normalize(w, gs)          # wn: [o, ng, gs]
    flat = wn.reshape(-1)                         # 归一化标量流
    npad = (d - flat.numel() % d) % d
    if npad:
        flat = torch.nn.functional.pad(flat, (0, npad))
    vecs = flat.reshape(-1, d)                     # [M, d]
    K = 1 << (bits * d)
    C = _kmeans_fit(vecs, K, iters=iters, seed=seed)
    a = _assign(vecs, C)
    q = C[a].reshape(-1)[:flat.numel() - npad if npad else flat.numel()]
    wn_q = q.reshape(o, -1, gs)
    return (wn_q * amax).reshape(o, -1)[:, :i]


def wsq_scalar_rot_deq(w, bits, gs=128, seed=0):
    w = w.float(); o, i = w.shape
    H = _hadamard(i, seed, w.device, w.dtype)
    return (wsq_scalar_deq(w @ H.t(), bits, gs) @ H).contiguous()


def vq_rot_deq(w, bits, d, gs=128, seed=0, iters=12):
    w = w.float(); o, i = w.shape
    H = _hadamard(i, seed, w.device, w.dtype)
    return (vq_deq(w @ H.t(), bits, d, gs, seed, iters) @ H).contiguous()


def eval_ppl(model, tokenizer, device, text, stride=512):
    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    window = min(2048, getattr(model.config, "max_position_embeddings", 2048))
    seq_len = input_ids.size(1)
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
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kmeans-iters", type=int, default=12)
    ap.add_argument("--ppl-data", type=str,
                    default="eval/general/wikitext2/raw/test.txt")
    ap.add_argument("--output", type=str, default="results/rotation_vq_wsq2.json")
    ap.add_argument("--skip-ppl", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    gs = args.group_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    K = 1 << (args.bits * args.vq_dim)
    logger.info(f"Loading model: {args.model} | bits={args.bits} vq_dim={args.vq_dim} K={K}")
    model_orig = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)

    # ── Part 1: per-module MSE (标量-rot vs VQ-rot) ──
    logger.info(f"=== MSE (bits={args.bits}, vq_dim={args.vq_dim}, layers={args.layers}) ===")
    per_module = {}
    ms_scalar, ms_vq = [], []
    for li in args.layers:
        layer = model_orig.model.layers[li]
        for mn in MODULES:
            w = _get_module(layer, mn).weight.data.to(device).float()
            q_s = wsq_scalar_rot_deq(w, args.bits, gs, seed=args.seed)
            q_v = vq_rot_deq(w, args.bits, args.vq_dim, gs, seed=args.seed,
                             iters=args.kmeans_iters)
            m_s = ((w - q_s) ** 2).mean().item()
            m_v = ((w - q_v) ** 2).mean().item()
            per_module[f"L{li}.{mn}"] = {"mse_scalar_rot": m_s, "mse_vq_rot": m_v,
                                          "ratio": m_v / m_s if m_s else float("nan")}
            ms_scalar.append(m_s); ms_vq.append(m_v)
            logger.info(f"  L{li}.{mn}: scalar-rot {m_s:.2e} | vq-rot {m_v:.2e} "
                        f"({m_v/m_s:.1%})")
            del w, q_s, q_v
            if device.type == "cuda":
                torch.cuda.empty_cache()
    summary = {
        "mse_scalar_rot_mean": float(np.mean(ms_scalar)),
        "mse_vq_rot_mean": float(np.mean(ms_vq)),
        "mse_vq_vs_scalar": float(np.mean(ms_vq) / np.mean(ms_scalar)),
    }
    logger.info(f"SUMMARY MSE scalar-rot={summary['mse_scalar_rot_mean']:.2e} "
                f"vq-rot={summary['mse_vq_rot_mean']:.2e} "
                f"({summary['mse_vq_vs_scalar']:.1%})")

    # ── Part 2: 端到端 PPL ──
    ppl_results = []
    if not args.skip_ppl:
        if os.path.exists(args.ppl_data):
            with open(args.ppl_data) as f:
                text = f.read()
        else:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
            text = "\n\n".join(ds["text"])
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        methods = [
            ("FP16", None),
            (f"WSQ{args.bits}-rot-scalar",
             lambda w: wsq_scalar_rot_deq(w, args.bits, gs, seed=args.seed)),
            (f"WSQ{args.bits}-rot-VQd{args.vq_dim}",
             lambda w: vq_rot_deq(w, args.bits, args.vq_dim, gs, seed=args.seed,
                                  iters=args.kmeans_iters)),
        ]
        for mname, qfn in methods:
            logger.info(f"  PPL: {mname}")
            m = copy.deepcopy(model_orig)
            if qfn is not None:
                for li in args.layers:
                    layer = m.model.layers[li]
                    for mn in MODULES:
                        mod = _get_module(layer, mn)
                        w = mod.weight.data.to(device).float()
                        mod.weight.data = qfn(w).half().cpu()
                        del w
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
            m = m.to(device); m.eval()
            t0 = time.time()
            ppl = eval_ppl(m, tokenizer, device, text)
            logger.info(f"    {mname}: PPL={ppl:.4f} ({time.time()-t0:.0f}s)")
            ppl_results.append({"method": mname, "ppl": ppl})
            del m; gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out = {"experiment": "rotation_vq_wsq_lowbit", "model": args.model,
           "bits": args.bits, "vq_dim": args.vq_dim, "codebook_K": K,
           "layers_quantized": args.layers, "group_size": gs, "seed": args.seed,
           "summary": summary, "per_module": per_module, "ppl_results": ppl_results}
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved -> {args.output}")

    print(f"\n{'='*70}\nRotation: scalar vs VQ-d{args.vq_dim} "
          f"(WSQ {args.bits}bit, layers {args.layers})\n{'='*70}")
    print(f"  MSE : scalar-rot {summary['mse_scalar_rot_mean']:.2e} -> "
          f"vq-rot {summary['mse_vq_rot_mean']:.2e} [{summary['mse_vq_vs_scalar']:.1%}]")
    for r in ppl_results:
        print(f"  PPL : {r['method']:<22} {r['ppl']:.4f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
