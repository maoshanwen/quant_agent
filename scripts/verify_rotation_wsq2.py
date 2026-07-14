#!/usr/bin/env python
"""最小验证: WSQ 低比特 + Hadamard 旋转 能否把 2bit 从崩溃拉回来.

对前 N 层的 7 个 Linear 各做两种重建 (fake-quant, 折叠回权重):
  - baseline : WSQ Nbit                       (无旋转, 与生产 quantize_wsq 同口径)
  - rotated  : W@H^T -> WSQ Nbit -> deq@H      (Hadamard 旋转, H 正交故折叠回权重)

指标:
  - per-module MSE (旋转 vs 无旋转)
  - group 归一化后 excess kurtosis (旋转前/后) —— 验证"旋转让分布趋高斯"
  - 端到端 PPL (前 N 层量化, 其余 FP16): FP16 / WSQ-norot / WSQ-rot

Usage:
    python scripts/verify_rotation_wsq2.py --model /path/to/qwen3_14B \
        --bits 2 --layers 0 1 2 3 --output results/rotation_wsq2.json
"""
from __future__ import annotations
import argparse, copy, gc, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from scipy import stats as sp_stats

from quant_agent.atomic.ops import wsq_levels
from quant_agent.atomic.hadamard import random_hadamard_matrix

import logging
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("rot-wsq2")

MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
           "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def _pad_group(w, gs):
    o, i = w.shape
    n_groups = (i + gs - 1) // gs
    padded = i if i % gs == 0 else n_groups * gs
    if padded > i:
        w = torch.nn.functional.pad(w, (0, padded - i))
    return w, o, i


def wsq_quant_deq(w, bits, gs=128):
    """WSQ Nbit 重建 (与 AtomicOps.quantize_wsq 同口径), 返回反量化 fp 权重."""
    w = w.float()
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    levels = wsq_levels(bits).to(w.device)
    bounds = ((levels[:-1] + levels[1:]) / 2).contiguous()
    idx = torch.searchsorted(bounds, wn.contiguous())
    wq = levels[idx] * amax
    return wq.reshape(o, -1)[:, :i]


def wsq_quant_deq_rot(w, bits, gs=128, seed=0):
    """W@H^T -> WSQ Nbit -> deq@H. H 块对角 Hadamard, 正交故折叠回权重."""
    w = w.float()
    o, i = w.shape
    H = random_hadamard_matrix(i, seed=seed).to(w.device, w.dtype)  # [i, i]
    w_rot = w @ H.t()
    w_rot_q = wsq_quant_deq(w_rot, bits, gs)
    return (w_rot_q @ H).contiguous()


def excess_kurtosis_groups(w, gs=128, sample=300, seed=0, rotate=False, rot_seed=0):
    """group 归一化后各 group 的 excess kurtosis 均值 (Fisher; 高斯=0)."""
    w = w.float()
    if rotate:
        o, i = w.shape
        H = random_hadamard_matrix(i, seed=rot_seed).to(w.device, w.dtype)
        w = w @ H.t()
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = (wg / amax).reshape(-1, gs).cpu().numpy()
    ng = wn.shape[0]
    rng = np.random.default_rng(seed)
    idxs = rng.choice(ng, min(sample, ng), replace=False)
    ks = [float(sp_stats.kurtosis(wn[k])) for k in idxs]
    return float(np.mean(ks))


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
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ppl-data", type=str,
                    default="eval/general/wikitext2/raw/test.txt")
    ap.add_argument("--output", type=str, default="results/rotation_wsq2.json")
    ap.add_argument("--skip-ppl", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    gs = args.group_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading model: {args.model}")
    model_orig = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True)

    # ── Part 1: per-module MSE + kurtosis (旋转前/后) ──
    logger.info(f"=== MSE + kurtosis (bits={args.bits}, layers={args.layers}) ===")
    per_module = {}
    mse_norot_all, mse_rot_all = [], []
    kurt_pre_all, kurt_post_all = [], []
    for li in args.layers:
        layer = model_orig.model.layers[li]
        for mn in MODULES:
            w = _get_module(layer, mn).weight.data.to(device).float()
            q0 = wsq_quant_deq(w, args.bits, gs)
            q1 = wsq_quant_deq_rot(w, args.bits, gs, seed=args.seed)
            mse0 = ((w - q0) ** 2).mean().item()
            mse1 = ((w - q1) ** 2).mean().item()
            k_pre = excess_kurtosis_groups(w, gs, seed=args.seed, rotate=False)
            k_post = excess_kurtosis_groups(w, gs, seed=args.seed, rotate=True,
                                            rot_seed=args.seed)
            label = f"L{li}.{mn}"
            per_module[label] = {
                "mse_norot": mse0, "mse_rot": mse1,
                "mse_ratio": mse1 / mse0 if mse0 else float("nan"),
                "kurt_pre": k_pre, "kurt_post": k_post,
            }
            mse_norot_all.append(mse0); mse_rot_all.append(mse1)
            kurt_pre_all.append(k_pre); kurt_post_all.append(k_post)
            logger.info(f"  {label}: MSE {mse0:.2e} -> {mse1:.2e} "
                        f"({mse1/mse0:.1%}) | kurt {k_pre:.2f} -> {k_post:.2f}")
            del w, q0, q1
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = {
        "mse_norot_mean": float(np.mean(mse_norot_all)),
        "mse_rot_mean": float(np.mean(mse_rot_all)),
        "mse_rot_vs_norot": float(np.mean(mse_rot_all) / np.mean(mse_norot_all)),
        "kurt_pre_mean": float(np.mean(kurt_pre_all)),
        "kurt_post_mean": float(np.mean(kurt_post_all)),
    }
    logger.info(f"SUMMARY MSE norot={summary['mse_norot_mean']:.2e} "
                f"rot={summary['mse_rot_mean']:.2e} "
                f"({summary['mse_rot_vs_norot']:.1%}) | "
                f"kurt {summary['kurt_pre_mean']:.2f} -> "
                f"{summary['kurt_post_mean']:.2f}")

    # ── Part 2: 端到端 PPL (前 N 层量化, 其余 FP16) ──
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
            (f"WSQ{args.bits}-norot", lambda w: wsq_quant_deq(w, args.bits, gs)),
            (f"WSQ{args.bits}-rot",
             lambda w: wsq_quant_deq_rot(w, args.bits, gs, seed=args.seed)),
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

    out = {
        "experiment": "rotation_wsq_lowbit",
        "model": args.model, "bits": args.bits,
        "layers_quantized": args.layers, "group_size": gs, "seed": args.seed,
        "summary": summary, "per_module": per_module, "ppl_results": ppl_results,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved -> {args.output}")

    print(f"\n{'='*70}\nRotation vs No-Rotation (WSQ {args.bits}bit, "
          f"layers {args.layers})\n{'='*70}")
    print(f"  MSE   : {summary['mse_norot_mean']:.2e} (norot) -> "
          f"{summary['mse_rot_mean']:.2e} (rot)  [{summary['mse_rot_vs_norot']:.1%}]")
    print(f"  Kurt  : {summary['kurt_pre_mean']:.2f} (pre) -> "
          f"{summary['kurt_post_mean']:.2f} (post rotation)")
    for r in ppl_results:
        print(f"  PPL   : {r['method']:<16} {r['ppl']:.4f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
