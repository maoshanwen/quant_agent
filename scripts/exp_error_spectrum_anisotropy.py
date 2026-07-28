#!/usr/bin/env python3
"""实验 A：量化误差能量算子 G = E^T E 的各向异性谱分析.

验证 §3.2 理论：
  ||δh||^2 = h^T G h,  G = E^T E,  E = W - Q(W)

理论主张：
  1. 均匀网格 + 分布失配 -> E 在失配区域集中大误差 -> G 高度各向异性
     （少数大特征值 = “高误差子空间”）。
  2. 跳变层 G 的各向异性 > 非跳变层（结构性危险更强）。
  3. WSQ（Hadamard 旋转 + 分布自适应 VQ）-> E 误差均衡 -> G 趋向各向同性。

只需权重 + 量化器，不需模型前向，内存高效、可复现。
三组对照分离“旋转”与“分布自适应”各自贡献：
  - uniform     : 无旋转 + 均匀 RTN          （基线，分布失配）
  - rot_uniform : Hadamard 旋转 + 均匀 RTN    （仅旋转）
  - wsq         : Hadamard 旋转 + VQ 码本     （完整 WSQ）

各向异性指标（基于 E 的奇异值 σ_i，G 特征值 = σ_i^2）：
  - top1 能量占比   = σ_1^2 / Σσ_i^2          （越高越各向异性）
  - top-k 能量占比  = Σ_{i≤k} σ_i^2 / Σσ_i^2
  - 有效秩          = exp(-Σ p_i log p_i)      （越低越各向异性）
  - 条件数          = σ_max / σ_min

Usage:
    python scripts/exp_error_spectrum_anisotropy.py --model /path/to/qwen3_14B \
        --bits 2 --vq-dim 4 --layers 6,33,39 \
        --output results/lab/error_spectrum/error_spectrum.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

# 复用 WSQ(VQ) 量化实现，保证与正式 fake-quant 口径完全一致
from make_wsq_rot_vq_fakequant import vq_rot_deq, _hadamard, _pad_group

MODULES_DEFAULT = ["mlp.down_proj", "mlp.gate_proj", "self_attn.q_proj"]


# ---------------- 量化器 ----------------
def uniform_quant(w: torch.Tensor, bits: int, gs: int) -> torch.Tensor:
    """per-group 对称均匀 RTN（无旋转），与 WSQ 的归一化口径对齐.

    归一化到 [-1,1] 后施加 2^bits 个等间距对称码字，再反映射。
    """
    w = w.float()
    o0, i0 = w.shape
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax                       # [-1, 1]
    levels = 1 << bits                   # 2^bits
    scale = (levels - 1) / 2.0           # bits=2 -> 1.5
    q = torch.round(wn * scale).clamp(-scale, scale) / scale
    wn_q = (q * amax).reshape(o, -1)[:, :i0]
    return wn_q.contiguous()


def rot_uniform_quant(w: torch.Tensor, bits: int, gs: int, seed: int = 0) -> torch.Tensor:
    """Hadamard 旋转 + 均匀 RTN（仅旋转，无 VQ），用于分离旋转贡献."""
    w = w.float()
    o0, i0 = w.shape
    H = _hadamard(i0, seed, w.device, w.dtype)
    w = w @ H.t()
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    levels = 1 << bits
    scale = (levels - 1) / 2.0
    q = torch.round(wn * scale).clamp(-scale, scale) / scale
    wn_q = (q * amax).reshape(o, -1)[:, :i]
    return (wn_q @ H).contiguous()


def wsq_quant(w: torch.Tensor, bits: int, vq_dim: int, gs: int, seed: int = 0,
              iters: int = 12) -> torch.Tensor:
    """完整 WSQ：Hadamard 旋转 + per-group 归一化 + d 维 VQ 码本."""
    return vq_rot_deq(w, bits, vq_dim, gs, seed=seed, iters=iters)


# ---------------- 各向异性指标 ----------------
def anisotropy(E: torch.Tensor, top_k: int = 16) -> dict:
    """计算 G = E^T E 的各向异性谱指标（通过 E 的奇异值）."""
    E = E.float()
    s = torch.linalg.svdvals(E)          # 降序奇异值
    energy = (s * s)
    total = energy.sum().item()
    if total <= 0.0:
        return {"top1": 0.0, "topk": 0.0, "eff_rank": 0.0,
                "cond": float("inf"), "fro2": 0.0, "n_sv": int(s.numel())}
    p = energy / total
    top1 = p[0].item()
    topk = p[:top_k].sum().item()
    p_nz = p[p > 1e-12]
    entropy = -(p_nz * p_nz.log()).sum().item()
    eff_rank = float(np.exp(entropy))
    s_min = s[-1].item()
    cond = (s[0].item() / s_min) if s_min > 1e-12 else float("inf")
    return {"top1": top1, "topk": topk, "eff_rank": eff_rank,
            "cond": cond, "fro2": total, "n_sv": int(s.numel())}


def rel_err(W: torch.Tensor, Q: torch.Tensor) -> float:
    """相对 Frobenius 误差 ||W-Q||_F / ||W||_F."""
    num = (W - Q).norm().item()
    den = W.norm().item()
    return num / den if den > 0 else 0.0


# ---------------- 主流程 ----------------
def _get_module(layer, name: str):
    mod = layer
    for p in name.split("."):
        mod = getattr(mod, p)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 模型路径或本地目录")
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--vq-dim", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kmeans-iters", type=int, default=12)
    ap.add_argument("--layers", default="6,33,39",
                    help="逗号分隔的层号；'all' 表示扫描全部层")
    ap.add_argument("--modules", default=",".join(MODULES_DEFAULT))
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--output", default="results/lab/error_spectrum/error_spectrum.json")
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    from transformers import AutoModelForCausalLM
    print(f"[load] {args.model} (cpu, fp16) ...", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True, low_cpu_mem_usage=True)
    model.eval()
    layers = model.model.layers
    n_layers = len(layers)
    print(f"[load] done, {n_layers} layers, {time.time()-t0:.0f}s", flush=True)

    if args.layers.strip().lower() == "all":
        target_layers = list(range(n_layers))
    else:
        target_layers = [int(x) for x in args.layers.split(",") if x.strip() != ""]

    modules = [m.strip() for m in args.modules.split(",") if m.strip() != ""]

    results = {
        "model": args.model, "bits": args.bits, "vq_dim": args.vq_dim,
        "group_size": args.group_size, "seed": args.seed, "top_k": args.top_k,
        "layers": {}, "modules": modules,
    }

    print(f"[run] layers={target_layers} modules={modules} bits={args.bits} "
          f"vq_dim={args.vq_dim} gs={args.group_size}", flush=True)

    for li in target_layers:
        layer = layers[li]
        rec = {}
        for mn in modules:
            mod = _get_module(layer, mn)
            W = mod.weight.data.to(device).float()
            t1 = time.time()

            # 三组量化
            Q_u = uniform_quant(W, args.bits, args.group_size)
            Q_ru = rot_uniform_quant(W, args.bits, args.group_size, seed=args.seed)
            Q_w = wsq_quant(W, args.bits, args.vq_dim, args.group_size,
                            seed=args.seed, iters=args.kmeans_iters)

            E_u = W - Q_u
            E_ru = W - Q_ru
            E_w = W - Q_w

            rec[mn] = {
                "shape": list(W.shape),
                "rel_err": {
                    "uniform": rel_err(W, Q_u),
                    "rot_uniform": rel_err(W, Q_ru),
                    "wsq": rel_err(W, Q_w),
                },
                "anisotropy": {
                    "uniform": anisotropy(E_u, args.top_k),
                    "rot_uniform": anisotropy(E_ru, args.top_k),
                    "wsq": anisotropy(E_w, args.top_k),
                },
            }
            del W, Q_u, Q_ru, Q_w, E_u, E_ru, E_w
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  L{li:>2d} {mn:>18s} {str(rec[mn]['shape']):>16s} "
                  f"top1[u/ru/w]={rec[mn]['anisotropy']['uniform']['top1']:.3f}/"
                  f"{rec[mn]['anisotropy']['rot_uniform']['top1']:.3f}/"
                  f"{rec[mn]['anisotropy']['wsq']['top1']:.3f} "
                  f"({time.time()-t1:.1f}s)", flush=True)
        results["layers"][str(li)] = rec

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[save] {args.output}", flush=True)

    # 画图：各层 top1 能量占比（三组对比）
    try:
        _plot(results, args.output.replace(".json", ".png"))
    except Exception as e:
        print(f"[plot] skipped: {e}", flush=True)


def _plot(results: dict, fig_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    layers = sorted(int(k) for k in results["layers"].keys())
    modules = results["modules"]

    fig, axes = plt.subplots(1, len(modules), figsize=(5.2 * len(modules), 4),
                             squeeze=False)
    for j, mn in enumerate(modules):
        ax = axes[0][j]
        tu = [results["layers"][str(l)][mn]["anisotropy"]["uniform"]["top1"] for l in layers]
        tr = [results["layers"][str(l)][mn]["anisotropy"]["rot_uniform"]["top1"] for l in layers]
        tw = [results["layers"][str(l)][mn]["anisotropy"]["wsq"]["top1"] for l in layers]
        ax.plot(layers, tu, "o-", label="Uniform (no rot)", color="#d62728")
        ax.plot(layers, tr, "s--", label="Rot + Uniform", color="#ff7f0e")
        ax.plot(layers, tw, "^-", label="WSQ (rot+VQ)", color="#2ca02c")
        ax.set_xlabel("Layer")
        ax.set_ylabel("top-1 energy ratio $\\sigma_1^2/\\sum\\sigma_i^2$")
        ax.set_title(mn)
        ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Anisotropy of $G=E^\\top E$  (bits={results['bits']}, "
                 f"vq_dim={results['vq_dim']})", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    print(f"[plot] {fig_path}", flush=True)


if __name__ == "__main__":
    main()
