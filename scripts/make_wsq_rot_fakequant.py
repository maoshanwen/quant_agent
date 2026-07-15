#!/usr/bin/env python
"""全模型 WSQ 低比特 + Hadamard 旋转 (fake-quant, 存 FP16), 供通用评测.

对全部 40 层的 7 个 Linear 做: W@H^T -> WSQ Nbit -> deq@H (H 正交, 折叠回权重),
产出标准 HF FP16 目录, 与 OmniQuant/QuIP# 的反量化存盘评测口径一致
(误差已注入, 存储为 dense FP16; 真实 packed 部署需另存 packed Q(WH^T)+激活旋转).

Usage:
    python scripts/make_wsq_rot_fakequant.py \
        --model /path/to/qwen3_14B --bits 2 \
        --output-dir /path/to/qwen3_14B_wsq2_rot_fakequant
"""
from __future__ import annotations
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from quant_agent.atomic.ops import wsq_levels
from quant_agent.atomic.hadamard import random_hadamard_matrix

import logging
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("mk-rot-fq")

MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
           "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def wsq_quant_deq(w, bits, gs=128):
    """WSQ Nbit 重建 (与 AtomicOps.quantize_wsq 同口径)."""
    w = w.float()
    o, i = w.shape
    n_groups = (i + gs - 1) // gs
    padded = i if i % gs == 0 else n_groups * gs
    if padded > i:
        w = torch.nn.functional.pad(w, (0, padded - i))
    wg = w.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    levels = wsq_levels(bits).to(w.device)
    bounds = ((levels[:-1] + levels[1:]) / 2).contiguous()
    idx = torch.searchsorted(bounds, wn.contiguous())
    wq = levels[idx] * amax
    return wq.reshape(o, -1)[:, :i]


def wsq_quant_deq_rot(w, bits, gs=128, seed=0, _cache={}):
    """W@H^T -> WSQ Nbit -> deq@H. H 块对角 Hadamard, 正交故折叠回权重.

    H 按 in_features 缓存 (同维度复用同一确定性矩阵, seed 固定)."""
    w = w.float()
    o, i = w.shape
    key = (i, seed, w.device.type)
    H = _cache.get(key)
    if H is None:
        H = random_hadamard_matrix(i, seed=seed).to(w.device, w.dtype)
        _cache[key] = H
    w_rot = w @ H.t()
    w_rot_q = wsq_quant_deq(w_rot, bits, gs)
    return (w_rot_q @ H).contiguous()


def _get_module(layer, name):
    mod = layer
    for p in name.split("."):
        mod = getattr(mod, p)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-rotate", action="store_true",
                    help="baseline: WSQ Nbit fake-quant 无旋转 (对照)")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    gs = args.group_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True)

    layers = model.model.layers
    n_layers = len(layers)
    tag = f"WSQ{args.bits}" + ("-norot" if args.no_rotate else "-rot")
    logger.info(f"=== {tag} fake-quant over {n_layers} layers x {len(MODULES)} modules ===")
    t0 = time.time()
    n_done = 0
    for li in range(n_layers):
        layer = layers[li]
        for mn in MODULES:
            mod = _get_module(layer, mn)
            w = mod.weight.data.to(device).float()
            if args.no_rotate:
                wq = wsq_quant_deq(w, args.bits, gs)
            else:
                wq = wsq_quant_deq_rot(w, args.bits, gs, seed=args.seed)
            mod.weight.data = wq.half().cpu()
            n_done += 1
            del w, wq
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if (li + 1) % 8 == 0 or li == n_layers - 1:
            logger.info(f"  layer {li+1}/{n_layers} done "
                        f"({n_done} modules, {time.time()-t0:.0f}s)")

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info(f"Saving fake-quant FP16 model -> {args.output_dir}")
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.save_pretrained(args.output_dir)
    logger.info(f"DONE {tag} -> {args.output_dir} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
