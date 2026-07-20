#!/usr/bin/env python
"""GPTQ + WSQ 组合验证实验 — 2×2 因子设计

实验条件:
  模型: Qwen3-14B (FP16 PPL=8.1279)
  量化: W4 (weight-only 4-bit), group_size=128
  量化层: layers 0-9 (10/40), 其余保持 FP16
  校准: WikiText-2 text (128 × 2048 tokens, 用于 GPTQ Hessian)
  评测: WikiText-2 test PPL (sliding window=2048, stride=512)
  硬件: NVIDIA A100

方法 (2×2 + 对照):
  A. RTN  + Uniform (sym4)        — 最简基线
  B. RTN  + WSQ                   — 非均匀级别
  C. GPTQ + Uniform (sym4)        — Hessian 引导舍入
  D. GPTQ + WSQ                   — 组合方案
  E. RTN  + Asym (zero_point)     — 非对称参考
  F. RTN  + WSQ + sparse 0.1%    — WSQ + outlier 提取

Usage:
    python scripts/gptq_wsq_experiment.py \
        --model /path/to/model \
        --layers 0 1 2 3 4 5 6 7 8 9
"""
from __future__ import annotations
import argparse, copy, gc, logging, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("gptq_wsq")

MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
           "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

# ═══════════ WSQ constants ═══════════

WSQ_LEVELS = torch.tensor([
    -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
])
WSQ_BOUNDS = (WSQ_LEVELS[:-1] + WSQ_LEVELS[1:]) / 2


# ═══════════ RTN quantization (vectorized) ═══════════

def _pad_group(w, gs):
    o, i = w.shape
    pad = (gs - i % gs) % gs
    return (F.pad(w, (0, pad)) if pad else w, o, i)

def rtn_uniform(w, gs=128):
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    s = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7
    q = (wg / s).round().clamp(-8, 7)
    return (q * s).reshape(o, -1)[:, :i]

def rtn_wsq(w, gs=128):
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    levels = WSQ_LEVELS.to(wn.device)
    bounds = WSQ_BOUNDS.to(wn.device)
    idx = torch.searchsorted(bounds, wn)
    return (levels[idx] * amax).reshape(o, -1)[:, :i]

def rtn_asym(w, gs=128):
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    s = ((hi - lo) / 15).clamp(min=1e-8)
    z = (-lo / s).round().clamp(0, 15)
    q = (wg / s + z).round().clamp(0, 15)
    return ((q - z) * s).reshape(o, -1)[:, :i]

def rtn_wsq_sparse(w, gs=128, outlier_pct=0.1):
    o, i = w.shape
    w_q = rtn_wsq(w, gs)
    error = (w - w_q).abs()
    n_out = max(1, int(o * i * outlier_pct / 100.0))
    threshold = torch.topk(error.reshape(-1), n_out).values[-1].item()
    mask = error >= threshold
    w_clean = w.clone()
    w_clean[mask] = 0.0
    w_q_clean = rtn_wsq(w_clean, gs)
    w_q_clean[mask] = w[mask]
    return w_q_clean, mask.sum().item()


# ═══════════ GPTQ quantization ═══════════

def gptq_quantize(W, H, mode="uniform", gs=128):
    """Block-wise GPTQ with configurable quantization levels.

    Args:
        W: [out_f, in_f] weight matrix (float32)
        H: [in_f, in_f] Hessian matrix X^T X / n_tokens (float32)
        mode: "uniform" (signed 4-bit sym) or "wsq"
        gs: group_size (= block_size for aligned processing)

    Returns:
        Q: [out_f, in_f] quantized-then-dequantized weight
    """
    W = W.clone().float()
    out_f, in_f = W.shape
    Q = torch.zeros_like(W)
    device = W.device

    # Damping for numerical stability
    damp = 0.01 * torch.diag(H).mean()
    H_reg = H + damp * torch.eye(in_f, device=device)

    # Cholesky inverse
    try:
        L = torch.linalg.cholesky(H_reg)
        H_inv = torch.cholesky_inverse(L)
    except RuntimeError:
        logger.warning("Cholesky failed, using direct inverse")
        H_inv = torch.linalg.inv(H_reg)

    levels = WSQ_LEVELS.to(device)
    bounds = WSQ_BOUNDS.to(device)

    for b in range(0, in_f, gs):
        b_end = min(b + gs, in_f)
        bsz = b_end - b

        # Group scale from CURRENT (possibly error-propagated) weights
        w_block = W[:, b:b_end]
        absmax = w_block.abs().amax(dim=1).clamp(min=1e-8)  # [out_f]

        Hinv_bb = H_inv[b:b_end, b:b_end]  # [bsz, bsz]
        Err = torch.zeros(out_f, bsz, device=device)

        for j in range(bsz):
            col = b + j
            w = W[:, col]

            # Quantize
            if mode == "wsq":
                wn = w / absmax
                idx = torch.searchsorted(bounds, wn)
                q = levels[idx] * absmax
            else:
                scale = absmax / 7.0
                q = (w / scale).round().clamp(-8, 7) * scale

            Q[:, col] = q
            d = Hinv_bb[j, j].clamp(min=1e-10)
            err = (w - q) / d
            Err[:, j] = err

            # Within-block error propagation
            if j < bsz - 1:
                W[:, col+1:b_end] -= err.unsqueeze(1) * Hinv_bb[j, j+1:].unsqueeze(0)

        # Cross-block error propagation
        if b_end < in_f:
            W[:, b_end:] -= Err @ H_inv[b:b_end, b_end:]

    return Q


# ═══════════ Hessian collection ═══════════

def get_module(layer, mod_name):
    parts = mod_name.split(".")
    mod = layer
    for p in parts:
        mod = getattr(mod, p)
    return mod

def collect_hessians(model, tokenizer, text, target_layers, n_samples=128,
                     seq_len=2048, device="cuda"):
    """Collect Hessian (X^T X) for each target linear module.

    Forward pass through FP16 model, hook into target layers' inputs.
    """
    logger.info(f"Collecting Hessians: {n_samples} samples × {seq_len} tokens")

    # Tokenize calibration data
    tokens = tokenizer(text, return_tensors="pt")["input_ids"][0]
    n_tokens = tokens.numel()

    hessians = {}   # key: "layer_idx.module_name" -> H matrix (CPU, float32)
    n_counted = {}  # token count per module

    # Register hooks
    hooks = []
    for li in target_layers:
        layer = model.model.layers[li]
        for mn in MODULES:
            mod = get_module(layer, mn)
            key = f"{li}.{mn}"
            hessians[key] = None
            n_counted[key] = 0

            def make_hook(k):
                def hook_fn(module, inp, out):
                    x = inp[0].detach().float()  # [batch, seq, in_f]
                    x = x.reshape(-1, x.shape[-1])  # [n_tok, in_f]
                    xtx = x.T @ x  # [in_f, in_f]
                    if hessians[k] is None:
                        hessians[k] = xtx.cpu()
                    else:
                        hessians[k] += xtx.cpu()
                    n_counted[k] += x.shape[0]
                return hook_fn

            hooks.append(mod.register_forward_hook(make_hook(key)))

    # Forward calibration samples
    model.eval()
    model = model.to(device)
    samples_done = 0
    with torch.no_grad():
        for start in range(0, n_tokens - seq_len, seq_len):
            if samples_done >= n_samples:
                break
            ids = tokens[start:start+seq_len].unsqueeze(0).to(device)
            model(ids)
            samples_done += 1
            if samples_done % 20 == 0:
                logger.info(f"  calibration: {samples_done}/{n_samples}")

    # Remove hooks
    for h in hooks:
        h.remove()

    # Normalize
    for k in hessians:
        if n_counted[k] > 0:
            hessians[k] /= n_counted[k]

    model = model.cpu()
    torch.cuda.empty_cache()

    logger.info(f"  Collected {len(hessians)} Hessians, "
                f"{samples_done} samples, "
                f"~{n_counted[list(n_counted.keys())[0]]} tokens/module")
    return hessians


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


# ═══════════ Bits calculation ═══════════

def calc_bits(mode, gs=128, n_outliers=0, n_params=1):
    if mode == "uniform":
        return 4.0 + 16.0 / gs
    elif mode == "wsq":
        return 4.0 + 16.0 / gs
    elif mode == "asym":
        return 4.0 + (16.0 + 4.0) / gs
    elif mode == "wsq_sparse":
        base = 4.0 + 16.0 / gs
        return base + n_outliers * 23.0 / n_params
    elif mode.startswith("gptq"):
        sub = mode.split("_", 1)[1]
        return calc_bits(sub, gs)
    return 16.0


# ═══════════ Main experiment ═══════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+",
                        default=list(range(10)))
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--cal-samples", type=int, default=128)
    parser.add_argument("--ppl-data", type=str,
                        default="eval/general/wikitext2/raw/test.txt")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    # ── Load data ──
    if os.path.exists(args.ppl_data):
        with open(args.ppl_data) as f:
            text = f.read()
    else:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
    logger.info(f"Eval text: {len(text)} chars")

    # ── Load model ──
    logger.info(f"Loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model_orig = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gs = args.group_size

    # ── Phase 1: Collect Hessians (for GPTQ methods) ──
    logger.info("=" * 60)
    logger.info("Phase 1: Collecting Hessians for GPTQ")
    logger.info("=" * 60)
    t0 = time.time()
    hessians = collect_hessians(
        model_orig, tokenizer, text, args.layers,
        n_samples=args.cal_samples, device=device)
    logger.info(f"Hessian collection: {time.time()-t0:.0f}s")

    # ── Phase 2: Quantize + Evaluate each method ──
    logger.info("=" * 60)
    logger.info("Phase 2: Quantize and evaluate")
    logger.info("=" * 60)

    methods = [
        ("FP16",              "fp16",         None),
        ("RTN Uniform",       "rtn",          "uniform"),
        ("RTN WSQ",           "rtn",          "wsq"),
        ("RTN Asym",          "rtn",          "asym"),
        ("GPTQ Uniform",      "gptq",         "uniform"),
        ("GPTQ WSQ",          "gptq",         "wsq"),
        ("RTN WSQ+sparse0.1", "rtn_sparse",   "wsq"),
    ]

    results = []

    for method_name, strategy, mode in methods:
        logger.info(f"\n>>> {method_name}")
        t0 = time.time()
        m = copy.deepcopy(model_orig)
        total_outliers = 0
        total_params = 0

        if strategy != "fp16":
            for li in args.layers:
                layer = m.model.layers[li]
                for mn in MODULES:
                    mod = get_module(layer, mn)
                    w = mod.weight.data.float()
                    out_f, in_f = w.shape
                    total_params += out_f * in_f

                    if strategy == "rtn":
                        if mode == "uniform":
                            w_q = rtn_uniform(w, gs)
                        elif mode == "wsq":
                            w_q = rtn_wsq(w, gs)
                        elif mode == "asym":
                            w_q = rtn_asym(w, gs)
                    elif strategy == "rtn_sparse":
                        w_q, n_out = rtn_wsq_sparse(w, gs, 0.1)
                        total_outliers += n_out
                    elif strategy == "gptq":
                        key = f"{li}.{mn}"
                        H = hessians[key].to(device)
                        w_gpu = w.to(device)
                        w_q = gptq_quantize(w_gpu, H, mode=mode, gs=gs)
                        w_q = w_q.cpu()
                        del H, w_gpu
                        torch.cuda.empty_cache()

                    mod.weight.data = w_q.half()

                logger.info(f"  layer {li} quantized")

        quant_time = time.time() - t0
        logger.info(f"  quantization: {quant_time:.0f}s")

        # Eval PPL
        m = m.to(device)
        m.eval()
        t1 = time.time()
        ppl = eval_ppl(m, tokenizer, device, text)
        ppl_time = time.time() - t1

        # Bits
        if strategy == "fp16":
            bits = 16.0
        elif strategy == "rtn_sparse":
            bits = calc_bits("wsq_sparse", gs, total_outliers, total_params)
        elif strategy == "gptq":
            bits = calc_bits(mode, gs)
        else:
            bits = calc_bits(mode, gs)

        results.append({
            "name": method_name, "ppl": ppl, "bits": bits,
            "outliers": total_outliers, "q_time": quant_time,
            "ppl_time": ppl_time,
        })
        logger.info(f"  PPL={ppl:.4f} bits={bits:.4f} "
                    f"({quant_time:.0f}s quant + {ppl_time:.0f}s eval)")

        del m; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # ── Phase 3: Results summary ──
    del model_orig, hessians; gc.collect()

    fp16_ppl = results[0]["ppl"]
    print(f"\n{'='*95}")
    print(f"GPTQ + WSQ Experiment — Qwen3-14B, layers {args.layers}")
    print(f"Conditions: W4 gs={gs}, cal={args.cal_samples}×2048tok, eval=WikiText-2 test")
    print(f"{'='*95}")
    print(f"  {'Method':<25} {'PPL':>9} {'ΔPPL':>9} {'bits':>7} "
          f"{'quant_s':>8} {'eval_s':>7}")
    print(f"  {'-'*85}")
    for r in results:
        delta = r["ppl"] - fp16_ppl
        ds = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        print(f"  {r['name']:<25} {r['ppl']:9.4f} {ds:>9} {r['bits']:7.3f} "
              f"{r['q_time']:7.0f}s {r['ppl_time']:6.0f}s")

    # 2×2 factorial analysis
    res_rtn_uni = next(r for r in results if r["name"] == "RTN Uniform")
    res_rtn_wsq = next(r for r in results if r["name"] == "RTN WSQ")
    res_gptq_uni = next(r for r in results if r["name"] == "GPTQ Uniform")
    res_gptq_wsq = next(r for r in results if r["name"] == "GPTQ WSQ")

    print(f"\n  === 2×2 因子分析 ===")
    print(f"  {'':15} {'Uniform':>12} {'WSQ':>12} {'WSQ 增益':>12}")
    print(f"  {'RTN':15} {res_rtn_uni['ppl']:12.4f} {res_rtn_wsq['ppl']:12.4f} "
          f"{res_rtn_uni['ppl']-res_rtn_wsq['ppl']:+12.4f}")
    print(f"  {'GPTQ':15} {res_gptq_uni['ppl']:12.4f} {res_gptq_wsq['ppl']:12.4f} "
          f"{res_gptq_uni['ppl']-res_gptq_wsq['ppl']:+12.4f}")
    print(f"  {'GPTQ 增益':15} "
          f"{res_rtn_uni['ppl']-res_gptq_uni['ppl']:+12.4f} "
          f"{res_rtn_wsq['ppl']-res_gptq_wsq['ppl']:+12.4f}")

    print(f"\n  === 各方法 vs FP16 ===")
    for r in results:
        delta = r["ppl"] - fp16_ppl
        if r["name"] != "FP16":
            eff = delta / (r["bits"] - 4.0) if r["bits"] > 4.0 else float("inf")
            print(f"  {r['name']:<25} ΔPPL={delta:+.4f}  "
                  f"overhead={r['bits']-4:.3f} bits  "
                  f"efficiency={eff:.2f} ΔPPL/overhead_bit")

    print(f"\n{'='*95}\n")


if __name__ == "__main__":
    main()
