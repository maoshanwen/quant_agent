#!/usr/bin/env python
"""对比不同量化策略: 同样 bits 预算下怎么花最值？

核心问题: 4 extra bits per group(128), 一个精确 zero 还是两个粗糙 zero？
以及: 能不能映射到均匀分布再量化？

只量化 layer 0, 快速对比 PPL + MSE.

Methods:
  1. sym4 gs=128           → 4.125 bits (baseline)
  2. asym4 gs=128           → 4.156 bits (+0.031, 1×4bit zero)
  3. split2z_2bit gs=128    → 4.156 bits (+0.031, 2×2bit zero, 同预算!)
  4. split2z_4bit gs=128    → 4.188 bits (+0.063, 2×4bit zero)
  5. sym4 gs=64             → 4.250 bits (double scales)
  6. asym4 gs=64            → 4.312 bits (double everything)
  7. wsq gs=128             → 4.125 bits (非均匀级别, 零额外存储)
  8. sym_shift gs=128       → 4.250 bits (+FP16 mean per group)

Usage:
    python scripts/compare_zero_strategies.py \
        --model /path/to/fp16_model --layers 0
"""
from __future__ import annotations
import argparse, copy, gc, logging, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("zero_cmp")


# ──────── quantization methods ────────

def _pad_group(w, gs):
    o, i = w.shape
    pad = (gs - i % gs) % gs
    return (F.pad(w, (0, pad)) if pad else w, o, i)

def quant_sym(w, gs=128):
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    s = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7
    q = (wg / s).round().clamp(-8, 7)
    return (q * s).reshape(o, -1)[:, :i]

def quant_asym(w, gs=128):
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    s = ((hi - lo) / 15).clamp(min=1e-8)
    z = (-lo / s).round().clamp(0, 15)
    q = (wg / s + z).round().clamp(0, 15)
    return ((q - z) * s).reshape(o, -1)[:, :i]

def quant_split2z(w, gs=128, z_bits=2):
    """共享 scale + 每半组独立 zero_point (非对称式).

    思路: 把 128 元素拆成 2×64, 共享 scale (由全组 range 决定),
    每半组有独立 z_bits 位 zero_point (对齐各半组的 min).

    与标准 asym 的区别:
      - asym gs=128: 1 个 scale + 1 个 4-bit zero → 0.15625 bits/param overhead
      - split 2×2bit: 1 个 scale + 2 个 2-bit zero → 0.15625 bits/param (同预算!)
      - split 2×4bit: 1 个 scale + 2 个 4-bit zero → 0.1875 bits/param
    """
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    half = gs // 2
    wg_lo = wg[:, :, :half]
    wg_hi = wg[:, :, half:]

    # 共享 scale: 来自全组的 min/max (非对称式)
    g_min = wg.amin(-1, keepdim=True)
    g_max = wg.amax(-1, keepdim=True)
    s = ((g_max - g_min) / 15).clamp(min=1e-8)

    # 每半组独立 zero_point: z = round(-min_half / scale)
    z_max = (1 << z_bits) - 1
    min_lo = wg_lo.amin(-1, keepdim=True)
    min_hi = wg_hi.amin(-1, keepdim=True)
    z_lo = (-min_lo / s).round().clamp(0, z_max)
    z_hi = (-min_hi / s).round().clamp(0, z_max)

    # 量化 (unsigned, 0-15)
    q_lo = (wg_lo / s + z_lo).round().clamp(0, 15)
    q_hi = (wg_hi / s + z_hi).round().clamp(0, 15)

    # 反量化
    r_lo = (q_lo - z_lo) * s
    r_hi = (q_hi - z_hi) * s

    result = torch.cat([r_lo, r_hi], dim=-1)
    return result.reshape(o, -1)[:, :i]

def quant_split2z_asym(w, gs=128, z_bits=4):
    """每半组独立非对称量化 (独立 scale + 独立 zero_point).

    等价于 gs=64 的非对称量化, 但概念上是 "两个零点".
    """
    return quant_asym(w, gs=gs//2)

def quant_double_quant(w, gs=128, scale_bits=8, super_gs=256):
    """Double quantization: 权重 4-bit + scale 也量化到 scale_bits.

    QLoRA 的核心思路: scale 本身也是冗余的, 可以再量化.
    存储: 4-bit weight + scale_bits-bit scale + 4-bit zero + FP16 super-scale
    """
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    n_groups_per_row = wg.shape[1]

    # 第一层: 正常非对称量化, 得到 FP16 scales 和 zeros
    lo = wg.amin(-1)    # [o, n_groups]
    hi = wg.amax(-1)
    scales_fp = ((hi - lo) / 15).clamp(min=1e-8)   # FP16 scales
    zeros_fp = (-lo / scales_fp).round().clamp(0, 15)

    # 第二层: 量化 scales 本身 (per super-group)
    scales_flat = scales_fp.reshape(-1)
    n_total = scales_flat.numel()
    pad_s = (super_gs - n_total % super_gs) % super_gs
    if pad_s:
        scales_padded = F.pad(scales_flat, (0, pad_s))
    else:
        scales_padded = scales_flat
    sg = scales_padded.reshape(-1, super_gs)

    s_max = (1 << scale_bits) - 1
    sg_min = sg.amin(-1, keepdim=True)
    sg_max = sg.amax(-1, keepdim=True)
    super_scale = ((sg_max - sg_min) / s_max).clamp(min=1e-15)
    sg_z = (-sg_min / super_scale).round()
    sg_q = (sg / super_scale + sg_z).round().clamp(0, s_max)
    sg_dq = (sg_q - sg_z) * super_scale

    scales_dq = sg_dq.reshape(-1)[:n_total].reshape(o, n_groups_per_row)

    # 用量化后的 scale 和原始 zero 重新量化权重
    s = scales_dq.unsqueeze(-1)
    z = zeros_fp.unsqueeze(-1)
    q = (wg / s + z).round().clamp(0, 15)
    result = (q - z) * s

    return result.reshape(o, -1)[:, :i]


def quant_sym_shift(w, gs=128):
    """对称量化 + per-group 均值偏移."""
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    mu = wg.mean(-1, keepdim=True)
    wc = wg - mu
    s = wc.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7
    q = (wc / s).round().clamp(-8, 7)
    return (q * s + mu).reshape(o, -1)[:, :i]

# WSQ: 非均匀量化级别 (QLoRA 的方法)
# 预计算 N(0,1) 的最优 4-bit 量化级别
WSQ_LEVELS = torch.tensor([
    -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
])

def quant_wsq(w, gs=128):
    """WSQ 非均匀量化: 级别按正态分布优化.

    用 searchsorted 避免创建 [..., 16] 的大张量导致 OOM.
    """
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax  # normalize to [-1, 1]

    levels = WSQ_LEVELS.to(wn.device)
    boundaries = (levels[:-1] + levels[1:]) / 2  # 15 midpoints
    idx = torch.searchsorted(boundaries, wn)      # O(n log 16), no expansion
    wq = levels[idx]

    return (wq * amax).reshape(o, -1)[:, :i]


# ──────── bits calculation ────────

def calc_bits(method, gs=128):
    """计算 effective bits/param (只算量化层的权重部分)."""
    n_groups = 1  # per-group overhead, normalized to per-element
    if method == "sym":
        return 4.0 + 16.0 / gs  # weight + FP16 scale
    elif method == "asym":
        return 4.0 + (16.0 + 4.0) / gs  # + 4bit zero
    elif method == "split2z_2bit":
        return 4.0 + 16.0 / gs + 2 * 2.0 / gs  # + 2×2bit zero
    elif method == "split2z_4bit":
        return 4.0 + 16.0 / gs + 2 * 4.0 / gs  # + 2×4bit zero
    elif method == "sym64":
        return 4.0 + 16.0 / 64  # gs=64
    elif method == "asym64":
        return 4.0 + (16.0 + 4.0) / 64
    elif method == "wsq":
        return 4.0 + 16.0 / gs  # same as sym (levels are fixed)
    elif method == "sym_shift":
        return 4.0 + (16.0 + 16.0) / gs  # + FP16 mean
    elif method == "dq8":
        # 4-bit weight + 8-bit quantized scale + 4-bit zero + FP16 super-scale
        # scale: 8/gs, zero: 4/gs, super-scale: 16/(gs*256) ≈ 0
        return 4.0 + (8.0 + 4.0) / gs + 16.0 / (gs * 256)
    elif method == "dq4":
        return 4.0 + (4.0 + 4.0) / gs + 16.0 / (gs * 256)
    return 0

# ──────── MSE comparison (fast, no inference) ────────

def mse_compare(w, gs=128):
    """Compare all methods on a single weight matrix, return MSE dict."""
    results = {}
    methods = {
        "sym4 gs=128": lambda: quant_sym(w, gs),
        "asym4 gs=128 (1×4bit zero)": lambda: quant_asym(w, gs),
        "split 2×2bit zero": lambda: quant_split2z(w, gs, z_bits=2),
        "split 2×4bit zero": lambda: quant_split2z(w, gs, z_bits=4),
        "sym4 gs=64": lambda: quant_sym(w, 64),
        "asym4 gs=64": lambda: quant_asym(w, 64),
        "WSQ gs=128": lambda: quant_wsq(w, gs),
        "sym+shift gs=128": lambda: quant_sym_shift(w, gs),
        "double_quant 8bit scale": lambda: quant_double_quant(w, gs, 8),
        "double_quant 4bit scale": lambda: quant_double_quant(w, gs, 4),
    }
    for name, fn in methods.items():
        wq = fn()
        mse = ((w - wq) ** 2).mean().item()
        results[name] = mse
    return results


# ──────── PPL evaluation ────────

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0])
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--ppl-data", type=str,
                        default="eval/general/wikitext2/raw/test.txt")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading {args.model}")
    model_orig = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True)

    modules = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj",
               "self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]

    gs = args.group_size

    # ──── Part 1: MSE comparison (fast) ────
    logger.info("=== MSE Comparison ===")
    all_mse = {}
    for li in args.layers:
        layer = model_orig.model.layers[li]
        for mn in modules:
            parts = mn.split(".")
            mod = layer
            for p in parts: mod = getattr(mod, p)
            w = mod.weight.data.float()
            label = f"L{li}.{mn}"
            mses = mse_compare(w, gs)
            for mname, mse in mses.items():
                if mname not in all_mse:
                    all_mse[mname] = []
                all_mse[mname].append(mse)
            logger.info(f"  {label}: " +
                " | ".join(f"{k}: {v:.2e}" for k, v in mses.items()))

    baseline_mse = sum(all_mse["sym4 gs=128"]) / len(all_mse["sym4 gs=128"])

    print(f"\n{'='*90}")
    print(f"MSE Comparison (avg over layers {args.layers} × {len(modules)} modules)")
    print(f"{'='*90}")

    bits_map = {
        "sym4 gs=128": calc_bits("sym", 128),
        "asym4 gs=128 (1×4bit zero)": calc_bits("asym", 128),
        "split 2×2bit zero": calc_bits("split2z_2bit", 128),
        "split 2×4bit zero": calc_bits("split2z_4bit", 128),
        "sym4 gs=64": calc_bits("sym64"),
        "asym4 gs=64": calc_bits("asym64"),
        "WSQ gs=128": calc_bits("wsq", 128),
        "sym+shift gs=128": calc_bits("sym_shift", 128),
        "double_quant 8bit scale": calc_bits("dq8", 128),
        "double_quant 4bit scale": calc_bits("dq4", 128),
    }

    print(f"  {'Method':<35} {'MSE':>10} {'vs sym':>8} {'bits':>7} {'extra':>7}")
    print(f"  {'-'*75}")
    for mname in all_mse:
        avg = sum(all_mse[mname]) / len(all_mse[mname])
        ratio = avg / baseline_mse
        bits = bits_map.get(mname, 0)
        extra = bits - calc_bits("sym", 128)
        print(f"  {mname:<35} {avg:10.2e} {ratio:7.1%} {bits:7.3f} {extra:+7.3f}")

    # ──── Part 2: PPL comparison ────
    logger.info("=== PPL Comparison ===")

    if os.path.exists(args.ppl_data):
        with open(args.ppl_data) as f: text = f.read()
    else:
        from datasets import load_dataset
        ds = load_dataset("wikitext","wikitext-2-raw-v1",split="test")
        text = "\n\n".join(ds["text"])

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ppl_methods = [
        ("FP16",                         lambda w: w),
        ("sym4 gs=128",                  lambda w: quant_sym(w, 128)),
        ("asym4 gs=128 (1×4bit zero)",   lambda w: quant_asym(w, 128)),
        ("split 2×2bit zero",            lambda w: quant_split2z(w, 128, 2)),
        ("split 2×4bit zero",            lambda w: quant_split2z(w, 128, 4)),
        ("sym4 gs=64",                   lambda w: quant_sym(w, 64)),
        ("asym4 gs=64",                  lambda w: quant_asym(w, 64)),
        ("WSQ gs=128",                   lambda w: quant_wsq(w, 128)),
        ("sym+shift gs=128",             lambda w: quant_sym_shift(w, 128)),
        ("double_quant 8bit scale",      lambda w: quant_double_quant(w, 128, 8)),
        ("double_quant 4bit scale",      lambda w: quant_double_quant(w, 128, 4)),
    ]

    ppl_results = []
    for mname, qfn in ppl_methods:
        m = copy.deepcopy(model_orig)
        for li in args.layers:
            layer = m.model.layers[li]
            for mn in modules:
                parts = mn.split(".")
                mod = layer
                for p in parts: mod = getattr(mod, p)
                w = mod.weight.data.float()
                mod.weight.data = qfn(w).half()
        m = m.to(device); m.eval()
        t0 = time.time()
        ppl = eval_ppl(m, tokenizer, device, text)
        elapsed = time.time() - t0
        bits = bits_map.get(mname, 16.0)
        ppl_results.append((mname, ppl, bits))
        logger.info(f"  {mname}: PPL={ppl:.4f} ({elapsed:.0f}s)")
        del m; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    del model_orig; gc.collect()

    fp16_ppl = ppl_results[0][1]
    print(f"\n{'='*90}")
    print(f"PPL Comparison (layers {args.layers} quantized, rest FP16)")
    print(f"{'='*90}")
    print(f"  {'Method':<35} {'PPL':>9} {'ΔPPL':>9} {'bits':>7} {'extra':>7}")
    print(f"  {'-'*75}")
    for mname, ppl, bits in ppl_results:
        delta = ppl - fp16_ppl
        ds = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        extra = bits - calc_bits("sym", 128)
        es = f"+{extra:.3f}" if extra >= 0 else f"{extra:.3f}"
        if mname == "FP16":
            es = "—"
        print(f"  {mname:<35} {ppl:9.4f} {ds:>9} {bits:7.3f} {es:>7}")

    # same-budget comparison
    print(f"\n  === 同预算对比 (4 extra bits per group = +0.031 bits/param) ===")
    print(f"  asym4 (1×4bit zero):   看上表")
    print(f"  split (2×2bit zero):   看上表")
    print(f"  (两者额外开销完全相同, 直接比 PPL)")

    print(f"\n{'='*90}\n")


if __name__ == "__main__":
    main()
