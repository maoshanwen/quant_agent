#!/usr/bin/env python
"""分析权重分布的对称性, 理解 asym vs sym 的差异来源.

对每个 group(128) 分析:
  1. 分布中心偏移: mean / max(|w|)  — 偏离 0 多少
  2. 量化区间浪费率: 对称量化浪费了多少格子
  3. step 比值: asym_step / sym_step  — 非对称精度提升多少
  4. MSE 比值: asym_mse / sym_mse

还探索两个优化方向:
  A. 最优裁剪 (optimal clipping): 不用 min/max 而是裁剪到最小 MSE 的 range
  B. 对称+偏移 (sym + learned zero): 对称量化 + 每 group 加一个 FP16 偏移量

Usage:
    python scripts/analyze_weight_symmetry.py \
        --model /path/to/fp16_model --layers 0 1 2 3 4
"""
from __future__ import annotations
import argparse, logging, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("symmetry")


def analyze_groups(w, gs=128):
    """Per-group symmetry analysis."""
    out_f, in_f = w.shape
    pad = (gs - in_f % gs) % gs
    w_work = F.pad(w, (0, pad)) if pad else w
    w_g = w_work.reshape(out_f, -1, gs)  # [out, n_groups, gs]

    # center offset ratio: |mean| / max(|w|)
    g_mean = w_g.mean(dim=-1)                  # [out, n_groups]
    g_amax = w_g.abs().amax(dim=-1).clamp(min=1e-8)
    offset_ratio = (g_mean.abs() / g_amax)     # 0=perfect sym, 1=all same sign

    # symmetric quantization
    qmax_s = 7
    scale_s = g_amax / qmax_s
    q_s = (w_g / scale_s.unsqueeze(-1)).round().clamp(-8, 7)
    w_s = q_s * scale_s.unsqueeze(-1)
    mse_s = ((w_g - w_s) ** 2).mean(dim=-1)    # [out, n_groups]

    # asymmetric quantization
    qmax_a = 15
    g_min = w_g.amin(dim=-1, keepdim=True)
    g_max = w_g.amax(dim=-1, keepdim=True)
    scale_a = ((g_max - g_min) / qmax_a).clamp(min=1e-8)
    zero_a = (-g_min / scale_a).round()
    q_a = (w_g / scale_a + zero_a).round().clamp(0, qmax_a)
    w_a = (q_a - zero_a) * scale_a
    mse_a = ((w_g - w_a) ** 2).mean(dim=-1)

    # step ratio
    step_ratio = (scale_a.squeeze(-1) / scale_s).clamp(max=2.0)

    # wasted levels in symmetric: levels outside [min, max]
    # symmetric covers [-amax, +amax], actual is [min, max]
    actual_range = (g_max - g_min).squeeze(-1)
    sym_range = 2 * g_amax
    waste_ratio = 1.0 - actual_range / sym_range.clamp(min=1e-8)

    # MSE ratio
    mse_ratio = mse_a / mse_s.clamp(min=1e-15)

    return {
        "offset_ratio": offset_ratio,       # |mean|/max — 偏移程度
        "waste_ratio": waste_ratio,          # 对称量化浪费率
        "step_ratio": step_ratio,            # asym_step/sym_step
        "mse_ratio": mse_ratio,              # asym_mse/sym_mse (越小 asym 越好)
        "mse_s": mse_s,
        "mse_a": mse_a,
    }


def quantize_sym_shift(w, gs=128):
    """对称量化 + per-group mean shift (先减均值再量化)."""
    out_f, in_f = w.shape
    pad = (gs - in_f % gs) % gs
    w_work = F.pad(w, (0, pad)) if pad else w
    w_g = w_work.reshape(out_f, -1, gs)
    g_mean = w_g.mean(dim=-1, keepdim=True)
    w_centered = w_g - g_mean
    amax = w_centered.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = (w_centered / scale).round().clamp(-8, 7)
    w_recon = q * scale + g_mean
    return w_recon.reshape(out_f, -1)[:, :in_f]


def quantize_optimal_clip(w, gs=128, clip_ratio=0.95):
    """非对称量化 + 最优裁剪 (丢弃极端值, 换取更小 step)."""
    out_f, in_f = w.shape
    pad = (gs - in_f % gs) % gs
    w_work = F.pad(w, (0, pad)) if pad else w
    w_g = w_work.reshape(out_f, -1, gs)
    # 用分位数裁剪
    lo = torch.quantile(w_g.float(), (1-clip_ratio)/2, dim=-1, keepdim=True)
    hi = torch.quantile(w_g.float(), 1-(1-clip_ratio)/2, dim=-1, keepdim=True)
    scale = ((hi - lo) / 15).clamp(min=1e-8)
    zero = (-lo / scale).round()
    q = (w_g / scale + zero).round().clamp(0, 15)
    w_recon = (q - zero) * scale
    return w_recon.reshape(out_f, -1)[:, :in_f]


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
    parser.add_argument("--layers", type=int, nargs="+", default=[0,1,2,3,4])
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--ppl", action="store_true",
                        help="also run PPL comparison (slow)")
    parser.add_argument("--ppl-data", type=str,
                        default="eval/general/wikitext2/raw/test.txt")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    logger.info(f"Loading {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True)

    modules = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj",
               "self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]

    # collect stats
    all_offset = []
    all_waste = []
    all_step = []
    all_mse_ratio = []
    per_module = {}

    for li in args.layers:
        layer = model.model.layers[li]
        for mn in modules:
            parts = mn.split(".")
            mod = layer
            for p in parts: mod = getattr(mod, p)
            w = mod.weight.data.float()
            label = f"L{li}.{mn}"
            stats = analyze_groups(w, args.group_size)

            off = stats["offset_ratio"]
            wst = stats["waste_ratio"]
            stp = stats["step_ratio"]
            msr = stats["mse_ratio"]

            per_module[label] = {
                "offset_mean": off.mean().item(),
                "offset_p90": off.quantile(0.9).item(),
                "waste_mean": wst.mean().item(),
                "step_mean": stp.mean().item(),
                "mse_ratio_mean": msr.mean().item(),
                "mse_ratio_p10": msr.quantile(0.1).item(),
                "shape": list(w.shape),
            }
            all_offset.append(off.reshape(-1))
            all_waste.append(wst.reshape(-1))
            all_step.append(stp.reshape(-1))
            all_mse_ratio.append(msr.reshape(-1))

    all_offset = torch.cat(all_offset)
    all_waste = torch.cat(all_waste)
    all_step = torch.cat(all_step)
    all_mse_ratio = torch.cat(all_mse_ratio)

    n_total = all_offset.numel()
    # sample for quantile (avoid OOM on large tensors)
    n_sample = min(n_total, 1000000)
    idx = torch.randperm(n_total)[:n_sample]
    off_s = all_offset[idx]
    wst_s = all_waste[idx]
    msr_s = all_mse_ratio[idx]

    print(f"\n{'='*95}")
    print(f"Weight Symmetry Analysis — Qwen3-14B layers {args.layers}, gs={args.group_size}")
    print(f"{'='*95}")

    print(f"\n  Global statistics ({n_total} groups, sampled {n_sample} for quantiles):")
    print(f"    Center offset |mean|/max:  mean={all_offset.mean():.4f}  "
          f"p50={off_s.median():.4f}  p90={off_s.quantile(0.9):.4f}  "
          f"p99={off_s.quantile(0.99):.4f}")
    print(f"    Sym wasted levels:         mean={all_waste.mean()*100:.1f}%  "
          f"p50={wst_s.median()*100:.1f}%  p90={wst_s.quantile(0.9)*100:.1f}%")
    print(f"    Asym/Sym step ratio:       mean={all_step.mean():.4f}  "
          f"(asym step smaller = better)")
    print(f"    Asym/Sym MSE ratio:        mean={all_mse_ratio.mean():.4f}  "
          f"p50={msr_s.median():.4f}  p10={msr_s.quantile(0.1):.4f}")
    print(f"    Groups where asym wins:    {(all_mse_ratio < 1.0).float().mean()*100:.1f}%")
    print(f"    Groups where asym wins big (<0.5): {(all_mse_ratio < 0.5).float().mean()*100:.1f}%")

    print(f"\n  Per-module breakdown:")
    print(f"    {'Module':<30} {'offset':>7} {'waste%':>7} "
          f"{'step_r':>7} {'mse_r':>7} {'mse_r_p10':>9}")
    print(f"    {'-'*75}")
    for label, s in per_module.items():
        print(f"    {label:<30} {s['offset_mean']:7.4f} {s['waste_mean']*100:6.1f}% "
              f"{s['step_mean']:7.4f} {s['mse_ratio_mean']:7.4f} {s['mse_ratio_p10']:9.4f}")

    # PPL comparison if requested
    if args.ppl:
        import copy, gc, time
        if os.path.exists(args.ppl_data):
            with open(args.ppl_data) as f: text = f.read()
        else:
            from datasets import load_dataset
            ds = load_dataset("wikitext","wikitext-2-raw-v1",split="test")
            text = "\n\n".join(ds["text"])

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def quant_sym(w, gs):
            o, i = w.shape
            pad = (gs - i % gs) % gs
            ww = F.pad(w, (0, pad)) if pad else w
            wg = ww.reshape(o, -1, gs)
            s = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7
            q = (wg / s).round().clamp(-8, 7)
            return (q * s).reshape(o, -1)[:, :i]

        def quant_asym(w, gs):
            o, i = w.shape
            pad = (gs - i % gs) % gs
            ww = F.pad(w, (0, pad)) if pad else w
            wg = ww.reshape(o, -1, gs)
            lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
            s = ((hi - lo) / 15).clamp(min=1e-8)
            z = (-lo / s).round()
            q = (wg / s + z).round().clamp(0, 15)
            return ((q - z) * s).reshape(o, -1)[:, :i]

        methods = {
            "FP16": lambda w, gs: w,
            "Sym 4bit": quant_sym,
            "Asym 4bit": quant_asym,
            "Sym+shift": quantize_sym_shift,
            "Asym clip95": lambda w, gs: quantize_optimal_clip(w, gs, 0.95),
            "Asym clip99": lambda w, gs: quantize_optimal_clip(w, gs, 0.99),
        }

        ppl_results = {}
        for mname, qfn in methods.items():
            m = copy.deepcopy(model)
            for li in args.layers:
                layer = m.model.layers[li]
                for mn in modules:
                    parts = mn.split(".")
                    mod = layer
                    for p in parts: mod = getattr(mod, p)
                    w = mod.weight.data.float()
                    mod.weight.data = qfn(w, args.group_size).half()
            m = m.to(device); m.eval()
            t0 = time.time()
            ppl = eval_ppl(m, tokenizer, device, text)
            ppl_results[mname] = ppl
            logger.info(f"  {mname}: PPL={ppl:.4f} ({time.time()-t0:.0f}s)")
            del m; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        fp16_ppl = ppl_results["FP16"]
        print(f"\n  PPL comparison (layers {args.layers} quantized, rest FP16):")
        print(f"    {'Method':<20} {'PPL':>8} {'ΔPPL':>8} {'extra info'}")
        print(f"    {'-'*60}")
        for mname, ppl in ppl_results.items():
            delta = ppl - fp16_ppl
            ds = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
            info = ""
            if mname == "Sym+shift":
                info = "+0.125 bits (FP16 mean per group)"
            elif mname == "Asym 4bit":
                info = "+0.031 bits (4bit zero_point)"
            elif "clip" in mname:
                info = "+0.031 bits (4bit zero_point)"
            print(f"    {mname:<20} {ppl:>8.4f} {ds:>8}  {info}")

    print(f"\n{'='*95}\n")


if __name__ == "__main__":
    main()
