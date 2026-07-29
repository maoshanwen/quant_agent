#!/usr/bin/env python
"""扭曲空间量化实验 — 验证"在变换空间中做均匀量化"的理论

核心问题: 不同的 warping function T(w) 将权重映射到变换空间后做均匀量化,
等价于在原始空间做不同的非均匀量化。哪种变换最优？

理论背景:
  - Companding (Bennett 1948): 最优压缩 c'(w) ∝ p(w)^{1/3}
  - 概率积分变换: CDF 映射使任何分布 → Uniform(0,1)
  - NF4 (Dettmers 2023): 假设 N(0,1), 用高斯 CDF 作为变换
  - 信息几何: Fisher 度量下等测地距离 = 最优量化级别
  - Zador (1966): 最优量化级别密度 λ*(w) ∝ p(w)^{1/3}

实验方法 (6 种 warping + 对照):

  1. Identity (Uniform)      — 无变换, 等间距量化 (baseline)
  2. Gaussian WSQ             — T = Φ(w), 高斯 CDF (标准 WSQ)
  3. E-WSQ (Empirical)         — T = F̂(w), 经验 CDF (数据驱动!)
  4. μ-law Companding         — T = sgn(w)·ln(1+μ|w|)/ln(1+μ)
  5. Bennett Optimal          — T: c'(w) ∝ p̂(w)^{1/3} (理论最优)
  6. Laplace WSQ              — T = Laplace CDF (厚尾分布)

创新点: E-WSQ (Empirical WSQ) 不假设高斯分布, 直接用每个 group 的
经验 CDF 构造量化级别。如果权重偏离正态, E-WSQ 应严格优于标准 WSQ。

Usage:
    python scripts/warped_space_quant.py \
        --model /path/to/model \
        --layers 0 1 2 3 4 5 6 7 8 9
"""
from __future__ import annotations
import argparse, copy, gc, json, logging, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F
import numpy as np
from scipy import stats as sp_stats
from scipy.special import erfinv

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("warped")

MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
           "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


# ═══════════════════════════════════════════════════
# 量化核心: 通用 warped-space quantizer
# ═══════════════════════════════════════════════════

def _pad_group(w, gs):
    o, i = w.shape
    pad = (gs - i % gs) % gs
    return (F.pad(w, (0, pad)) if pad else w, o, i)


def _compute_wsq_quantile_levels():
    """从 N(0,1) 分位数计算, 归一化到 [-1, 1]."""
    quantiles = [(2 * i + 1) / 32 for i in range(16)]
    levels = [float(sp_stats.norm.ppf(q)) for q in quantiles]
    # 归一化到 [-1, 1] (不是只 clamp 首尾!)
    max_abs = max(abs(l) for l in levels)
    levels = [l / max_abs for l in levels]
    return torch.tensor(levels, dtype=torch.float32)

# QLoRA 论文中的 NF4 级别 (Lloyd-Max 最优, 已在 [-1,1] 内)
WSQ_LEVELS = torch.tensor([
    -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
], dtype=torch.float32)

WSQ_QUANTILE_LEVELS = _compute_wsq_quantile_levels()


def quant_uniform_sym(w, gs=128):
    """Method 1: Identity (uniform symmetric) — baseline."""
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    s = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7
    q = (wg / s).round().clamp(-8, 7)
    return (q * s).reshape(o, -1)[:, :i]


def quant_wsq_quantile(w, gs=128):
    """Method 2a: Gaussian WSQ (归一化) — N(0,1) 分位数, 归一化到 [-1,1]."""
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax

    levels = WSQ_QUANTILE_LEVELS.to(wn.device)
    bounds = (levels[:-1] + levels[1:]) / 2
    idx = torch.searchsorted(bounds, wn)
    wq = levels[idx]

    return (wq * amax).reshape(o, -1)[:, :i]


def quant_wsq(w, gs=128):
    """Method 2b: WSQ — Lloyd-Max 最优级别 (QLoRA NF4 origin)."""
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax

    levels = WSQ_LEVELS.to(wn.device)
    bounds = (levels[:-1] + levels[1:]) / 2
    idx = torch.searchsorted(bounds, wn)
    wq = levels[idx]

    return (wq * amax).reshape(o, -1)[:, :i]


def quant_ewsq(w, gs=128):
    """Method 3: E-WSQ (Empirical WSQ) — T = F̂(w), 经验 CDF.

    创新: 不假设正态分布, 直接用每个 group 的实际权重分位数
    作为量化级别。对于偏离正态的 group, 这严格优于标准 WSQ。

    实现: 对每个 group 的 gs 个元素排序, 取 16 个等间距分位点
    作为量化级别, 然后用最近邻映射量化。

    额外存储: 16 个 FP16 级别 per group = 16×16/gs = 2.0 bits/param
    总 bits = 4 + 16/gs (scale) + 16×16/gs (levels) = 4 + 16/gs + 256/gs
    对 gs=128: 4 + 0.125 + 2.0 = 6.125 bits — 太贵!

    优化: 存储级别与 WSQ 级别的差值 (delta), 用 4-bit 量化 delta
    delta_bits = 16 × 4 / gs = 0.5 bits/param
    总 bits = 4 + 0.125 + 0.5 = 4.625 bits — 仍然较贵

    最终方案: "自适应 WSQ" — 只存 2 个参数 (skewness, kurtosis 校正)
    用这 2 个参数从高斯 WSQ 变形得到 adapted levels
    额外存储 = 2 × 8 / gs = 0.125 bits/param
    总 bits = 4 + 0.125 + 0.125 = 4.250 bits

    但为了实验验证"经验 CDF 是否真的更好", 这里先用 oracle 版本
    (假设级别可以免费存储), 只看 MSE/PPL 的理论上界。
    """
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax  # [-1, 1]

    # 对每个 group 独立计算经验分位数作为级别
    # quantiles at (2i+1)/32 for i=0..15
    quantile_points = torch.tensor([(2 * i + 1) / 32 for i in range(16)],
                                    device=wn.device, dtype=wn.dtype)

    sorted_wn, _ = wn.sort(dim=-1)  # [o, n_groups, gs]
    # 用线性插值取分位数
    positions = quantile_points * (gs - 1)  # float positions in sorted array
    pos_floor = positions.long().clamp(0, gs - 2)
    pos_frac = positions - pos_floor.float()

    # Gather values at floor and ceil positions
    levels_lo = sorted_wn.gather(-1, pos_floor.unsqueeze(0).unsqueeze(0).expand(
        sorted_wn.shape[0], sorted_wn.shape[1], -1))
    levels_hi = sorted_wn.gather(-1, (pos_floor + 1).unsqueeze(0).unsqueeze(0).expand(
        sorted_wn.shape[0], sorted_wn.shape[1], -1))
    levels = levels_lo + pos_frac.unsqueeze(0).unsqueeze(0) * (levels_hi - levels_lo)
    # levels: [o, n_groups, 16]

    # 最近邻量化: 每个元素找到最近的 level
    bounds = (levels[:, :, :-1] + levels[:, :, 1:]) / 2  # [o, n_groups, 15]
    idx = torch.searchsorted(bounds, wn)  # [o, n_groups, gs]
    wq = levels.gather(-1, idx)

    return (wq * amax).reshape(o, -1)[:, :i]


def quant_mulaw(w, gs=128, mu=255):
    """Method 4: μ-law Companding.

    T(w) = sgn(w) · ln(1 + μ|w|) / ln(1 + μ)
    在变换空间做均匀量化, 然后反变换回来。
    经典电信标准 (北美 G.711), 对小值区域放大。

    无额外存储 (μ 是全局常数)。
    """
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax  # [-1, 1]

    # μ-law 压缩: 映射到 [-1, 1]
    log1mu = math.log(1 + mu)
    compressed = torch.sign(wn) * torch.log1p(mu * wn.abs()) / log1mu

    # 在压缩空间做均匀对称量化 (16 levels: -7..+7 mapped to [-1,1])
    s_c = compressed.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7
    q = (compressed / s_c).round().clamp(-8, 7)
    compressed_q = q * s_c

    # μ-law 展开: 从压缩空间恢复
    expanded = torch.sign(compressed_q) * (
        torch.exp(compressed_q.abs() * log1mu) - 1) / mu

    return (expanded * amax).reshape(o, -1)[:, :i]


def quant_bennett_optimal(w, gs=128, n_bins=256):
    """Method 5: Bennett 最优压缩 — c'(w) ∝ p(w)^{1/3}.

    理论最优的 companding 函数 (Zador 1966, Bennett 1948):
    在高分辨率极限下, 最优量化级别密度 λ*(w) ∝ p(w)^{1/3}。
    对应的压缩函数 c(w) = ∫ p(t)^{1/3} dt (归一化后)。

    实现: 用直方图估计每个 group 的 p(w), 数值积分得到 c(w),
    在 c 空间做均匀量化。

    额外存储: 需要存 c(w) 或其参数 — 这里用 oracle 版本。
    """
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax  # [-1, 1]

    # 逐 group 计算 Bennett 最优量化级别
    result = torch.zeros_like(wg)
    wn_np = wn.cpu().numpy()

    for gi in range(wn.shape[0]):
        for gj in range(wn.shape[1]):
            group = wn_np[gi, gj]  # [gs]

            # 估计 PDF: KDE with Scott bandwidth
            kde = sp_stats.gaussian_kde(group, bw_method='scott')

            # 计算 c(w) = ∫_{-1}^{w} p(t)^{1/3} dt (数值积分)
            grid = np.linspace(-1.0, 1.0, n_bins + 1)
            pdf_vals = kde(grid)
            pdf_vals = np.maximum(pdf_vals, 1e-10)
            integrand = pdf_vals ** (1.0 / 3.0)

            # 累积积分 (梯形法)
            dx = grid[1] - grid[0]
            cdf_bennett = np.cumsum(integrand) * dx
            cdf_bennett -= cdf_bennett[0]
            cdf_bennett /= cdf_bennett[-1]  # normalize to [0, 1]

            # 在 Bennett 空间中等间距放 16 个级别
            target_u = np.array([(2 * k + 1) / 32 for k in range(16)])
            # 反变换: 找 grid 中 cdf_bennett 最接近 target_u 的位置
            levels = np.interp(target_u, cdf_bennett, grid)

            # 最近邻量化
            levels_t = torch.tensor(levels, dtype=wg.dtype, device=wg.device)
            bounds = (levels_t[:-1] + levels_t[1:]) / 2
            idx = torch.searchsorted(bounds, wn[gi, gj])
            result[gi, gj] = levels_t[idx]

    return (result * amax).reshape(o, -1)[:, :i]


def quant_wsq_laplace(w, gs=128):
    """Method 6: Laplace WSQ — T = Laplace CDF (厚尾分布).

    Laplace 分布比高斯更尖、尾更厚。如果权重分布更接近 Laplace,
    用 Laplace CDF 的分位数应比 Gaussian WSQ 更好。

    Laplace(0,1) 分位数: F^{-1}(p) = -sgn(p-0.5) · ln(1-2|p-0.5|)
    """
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax

    # Laplace(0,1) 分位数作为级别
    quantiles = [(2 * k + 1) / 32 for k in range(16)]
    levels = []
    for q in quantiles:
        if q < 0.5:
            lev = math.log(2 * q)
        elif q > 0.5:
            lev = -math.log(2 * (1 - q))
        else:
            lev = 0.0
        levels.append(lev)
    # normalize to [-1, 1]
    max_lev = max(abs(l) for l in levels)
    levels = [l / max_lev for l in levels]
    levels_t = torch.tensor(levels, dtype=wn.dtype, device=wn.device)

    bounds = (levels_t[:-1] + levels_t[1:]) / 2
    idx = torch.searchsorted(bounds, wn)
    wq = levels_t[idx]

    return (wq * amax).reshape(o, -1)[:, :i]


def quant_wsq_tukey(w, gs=128, lam=0.14):
    """Method 7: Tukey Lambda WSQ — 可调峰度的参数族.

    Tukey lambda 分布通过 λ 参数连续插值:
      λ=0.14 ≈ Normal, λ→0 → Logistic, λ<0 → 厚尾
    用实际权重拟合 λ, 然后用对应 CDF 的分位数作为级别。

    这是"自适应 WSQ"的一种实现: 存 1 个 λ per group。
    额外存储: 8 bits / gs = 0.0625 bits/param
    """
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = wg / amax

    # Tukey lambda 分位数函数: Q(p) = (p^λ - (1-p)^λ) / λ
    quantiles = [(2 * k + 1) / 32 for k in range(16)]
    if abs(lam) < 1e-10:
        # λ→0: logistic, Q(p) = ln(p/(1-p))
        levels = [math.log(q / (1 - q)) for q in quantiles]
    else:
        levels = [(q**lam - (1-q)**lam) / lam for q in quantiles]

    # normalize to [-1, 1]
    max_lev = max(abs(l) for l in levels)
    levels = [l / max_lev for l in levels]
    levels_t = torch.tensor(levels, dtype=wn.dtype, device=wn.device)

    bounds = (levels_t[:-1] + levels_t[1:]) / 2
    idx = torch.searchsorted(bounds, wn)
    wq = levels_t[idx]

    return (wq * amax).reshape(o, -1)[:, :i]


def quant_asym(w, gs=128):
    """对照: 标准非对称量化."""
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    s = ((hi - lo) / 15).clamp(min=1e-8)
    z = (-lo / s).round().clamp(0, 15)
    q = (wg / s + z).round().clamp(0, 15)
    return ((q - z) * s).reshape(o, -1)[:, :i]


# ═══════════════════════════════════════════════════
# 分布分析: 检验每个 group 的正态性
# ═══════════════════════════════════════════════════

def analyze_distribution(w, gs=128, n_sample_groups=200):
    """分析权重分布的正态性, 理解 WSQ 假设的准确性."""
    ww, o, i = _pad_group(w, gs)
    wg = ww.reshape(o, -1, gs)
    n_groups = wg.shape[0] * wg.shape[1]

    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    wn = (wg / amax).reshape(-1, gs).cpu().numpy()

    # 随机采样 groups
    indices = np.random.choice(n_groups, min(n_sample_groups, n_groups), replace=False)

    shapiro_pvals = []
    kurtosis_vals = []
    skewness_vals = []

    for idx in indices:
        group = wn[idx]
        try:
            _, p = sp_stats.shapiro(group)
            shapiro_pvals.append(p)
        except:
            pass
        kurtosis_vals.append(float(sp_stats.kurtosis(group)))
        skewness_vals.append(float(sp_stats.skew(group)))

    return {
        "n_groups_total": n_groups,
        "n_groups_sampled": len(indices),
        "shapiro_pass_rate_005": float(np.mean(np.array(shapiro_pvals) > 0.05)) if shapiro_pvals else 0,
        "shapiro_pval_median": float(np.median(shapiro_pvals)) if shapiro_pvals else 0,
        "kurtosis_mean": float(np.mean(kurtosis_vals)),
        "kurtosis_std": float(np.std(kurtosis_vals)),
        "kurtosis_excess_gt1": float(np.mean(np.abs(np.array(kurtosis_vals)) > 1)),
        "skewness_mean": float(np.mean(skewness_vals)),
        "skewness_std": float(np.std(skewness_vals)),
        "skewness_abs_gt05": float(np.mean(np.abs(np.array(skewness_vals)) > 0.5)),
    }


# ═══════════════════════════════════════════════════
# PPL evaluation
# ═══════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════
# MSE comparison (fast, per-module)
# ═══════════════════════════════════════════════════

def mse_compare(w, gs=128, skip_slow=False):
    """对比所有 warped-space 方法的 MSE."""
    methods = {
        "1.Uniform (identity)":      lambda: quant_uniform_sym(w, gs),
        "2a.WSQ-Quantile (Gauss归一化)": lambda: quant_wsq_quantile(w, gs),
        "2b.WSQ (Lloyd-Max)":  lambda: quant_wsq(w, gs),
        "3.E-WSQ (Empirical CDF)":    lambda: quant_ewsq(w, gs),
        "4.μ-law (μ=255)":           lambda: quant_mulaw(w, gs, mu=255),
        "4b.μ-law (μ=50)":          lambda: quant_mulaw(w, gs, mu=50),
        "6.Laplace WSQ":             lambda: quant_wsq_laplace(w, gs),
        "7.Tukey λ=0.14 (≈Normal)":  lambda: quant_wsq_tukey(w, gs, lam=0.14),
        "7b.Tukey λ=0.0 (Logistic)": lambda: quant_wsq_tukey(w, gs, lam=0.0),
        "7c.Tukey λ=-0.1 (厚尾)":    lambda: quant_wsq_tukey(w, gs, lam=-0.1),
        "8.Asym (zero_point)":       lambda: quant_asym(w, gs),
    }
    if not skip_slow:
        methods["5.Bennett Optimal"] = lambda: quant_bennett_optimal(w, gs)

    results = {}
    for name, fn in methods.items():
        t0 = time.time()
        wq = fn()
        elapsed = time.time() - t0
        mse = ((w - wq) ** 2).mean().item()
        results[name] = {"mse": mse, "time": elapsed}
    return results


# ═══════════════════════════════════════════════════
# bits calculation
# ═══════════════════════════════════════════════════

def calc_bits_map(gs=128):
    return {
        "1.Uniform (identity)":        4.0 + 16.0 / gs,
        "2a.WSQ-Quantile (Gauss归一化)":   4.0 + 16.0 / gs,
        "2b.WSQ (Lloyd-Max)":    4.0 + 16.0 / gs,
        "3.E-WSQ (Empirical CDF)":      4.0 + 16.0 / gs,  # oracle
        "4.μ-law (μ=255)":             4.0 + 16.0 / gs,
        "4b.μ-law (μ=50)":            4.0 + 16.0 / gs,
        "5.Bennett Optimal":           4.0 + 16.0 / gs,  # oracle
        "6.Laplace WSQ":               4.0 + 16.0 / gs,
        "7.Tukey λ=0.14 (≈Normal)":   4.0 + 16.0 / gs,
        "7b.Tukey λ=0.0 (Logistic)":  4.0 + 16.0 / gs,
        "7c.Tukey λ=-0.1 (厚尾)":     4.0 + 16.0 / gs,
        "8.Asym (zero_point)":         4.0 + (16.0 + 4.0) / gs,
    }
    # Note: E-WSQ 和 Bennett 的 oracle 假设级别免费存储
    # 实际部署需要额外存储级别信息 (+0.5~2 bits/param)
    # 这里只关心"理论上界": 最优 warping 能达到什么 MSE/PPL


# ═══════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Warped-space quantization experiment")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--ppl-data", type=str,
                        default="eval/general/wikitext2/raw/test.txt")
    parser.add_argument("--output", type=str,
                        default="results/warped_space_quant.json")
    parser.add_argument("--skip-bennett", action="store_true",
                        help="Skip Bennett optimal (very slow)")
    parser.add_argument("--skip-ppl", action="store_true",
                        help="Only run MSE comparison")
    parser.add_argument("--dist-analysis", action="store_true",
                        help="Analyze weight distribution normality")
    parser.add_argument("--ppl-indices", type=int, nargs="*", default=None,
                        help="Only eval PPL for these method indices (0=FP16,1=Uniform,...); default=all")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading model: {args.model}")
    model_orig = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu",
        trust_remote_code=True)

    gs = args.group_size
    bits_map = calc_bits_map(gs)

    # ═══════ Part 0: Distribution Analysis ═══════
    dist_results = {}
    if args.dist_analysis:
        logger.info("=== Distribution Analysis (Normality Test) ===")
        for li in args.layers[:3]:  # only first 3 layers
            layer = model_orig.model.layers[li]
            for mn in MODULES:
                parts = mn.split(".")
                mod = layer
                for p in parts:
                    mod = getattr(mod, p)
                w = mod.weight.data.float()
                label = f"L{li}.{mn}"
                dist = analyze_distribution(w, gs)
                dist_results[label] = dist
                logger.info(
                    f"  {label}: shapiro_pass={dist['shapiro_pass_rate_005']:.1%}, "
                    f"kurtosis={dist['kurtosis_mean']:.2f}±{dist['kurtosis_std']:.2f}, "
                    f"skew={dist['skewness_mean']:.3f}±{dist['skewness_std']:.2f}, "
                    f"|skew|>0.5: {dist['skewness_abs_gt05']:.1%}, "
                    f"|kurt|>1: {dist['kurtosis_excess_gt1']:.1%}")

        print(f"\n{'='*90}")
        print("Distribution Analysis: How Gaussian are the weight groups?")
        print(f"{'='*90}")
        print(f"  {'Module':<35} {'Shapiro':>8} {'Kurt':>8} {'Skew':>8} "
              f"{'|Kurt|>1':>8} {'|Skew|>.5':>9}")
        print(f"  {'-'*80}")
        for label, d in dist_results.items():
            print(f"  {label:<35} {d['shapiro_pass_rate_005']:7.1%} "
                  f"{d['kurtosis_mean']:7.2f} {d['skewness_mean']:7.3f} "
                  f"{d['kurtosis_excess_gt1']:7.1%} {d['skewness_abs_gt05']:8.1%}")
        print()

    # ═══════ Part 1: MSE Comparison ═══════
    logger.info("=== MSE Comparison (Warped-Space Methods) ===")
    all_mse = {}
    skip_slow = args.skip_bennett
    for li in args.layers:
        layer = model_orig.model.layers[li]
        for mn in MODULES:
            parts = mn.split(".")
            mod = layer
            for p in parts:
                mod = getattr(mod, p)
            w = mod.weight.data.float()
            label = f"L{li}.{mn}"
            mses = mse_compare(w, gs, skip_slow=skip_slow)
            for mname, info in mses.items():
                if mname not in all_mse:
                    all_mse[mname] = []
                all_mse[mname].append(info["mse"])
            logger.info(f"  {label}: " +
                " | ".join(f"{k}: {v['mse']:.2e} ({v['time']:.1f}s)"
                           for k, v in mses.items()))

    baseline_mse = np.mean(all_mse["1.Uniform (identity)"])

    print(f"\n{'='*90}")
    print(f"MSE Comparison (avg over layers {args.layers} × {len(MODULES)} modules)")
    print(f"Warping function → uniform quant in warped space → inverse warp")
    print(f"{'='*90}")
    print(f"  {'Method':<35} {'MSE':>10} {'vs Uniform':>10} {'bits':>7}")
    print(f"  {'-'*70}")
    for mname in sorted(all_mse.keys()):
        avg = np.mean(all_mse[mname])
        ratio = avg / baseline_mse
        bits = bits_map.get(mname, 0)
        print(f"  {mname:<35} {avg:10.2e} {ratio:9.1%} {bits:7.3f}")

    # ═══════ Part 2: PPL Comparison ═══════
    if not args.skip_ppl:
        logger.info("=== PPL Comparison ===")

        if os.path.exists(args.ppl_data):
            with open(args.ppl_data) as f:
                text = f.read()
        else:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
            text = "\n\n".join(ds["text"])

        tokenizer = AutoTokenizer.from_pretrained(
            args.model, trust_remote_code=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ppl_methods = [
            ("FP16",                         lambda w: w),
            ("1.Uniform (identity)",         lambda w: quant_uniform_sym(w, gs)),
            ("2a.WSQ-Quantile (Gauss归一化)",    lambda w: quant_wsq_quantile(w, gs)),
            ("2b.WSQ (Lloyd-Max)",     lambda w: quant_wsq(w, gs)),
            ("3.E-WSQ (Empirical CDF)",       lambda w: quant_ewsq(w, gs)),
            ("4.μ-law (μ=255)",              lambda w: quant_mulaw(w, gs, mu=255)),
            ("6.Laplace WSQ",                lambda w: quant_wsq_laplace(w, gs)),
            ("7.Tukey λ=0.14 (≈Normal)",    lambda w: quant_wsq_tukey(w, gs, lam=0.14)),
            ("7b.Tukey λ=0.0 (Logistic)",   lambda w: quant_wsq_tukey(w, gs, lam=0.0)),
            ("7c.Tukey λ=-0.1 (厚尾)",      lambda w: quant_wsq_tukey(w, gs, lam=-0.1)),
            ("8.Asym (zero_point)",          lambda w: quant_asym(w, gs)),
        ]

        if not skip_slow:
            ppl_methods.insert(6,
                ("5.Bennett Optimal",
                 lambda w: quant_bennett_optimal(w, gs)))

        # Optionally filter to a subset of methods for parallel execution
        if args.ppl_indices is not None:
            ppl_methods = [ppl_methods[i] for i in args.ppl_indices]

        ppl_results = []
        for mname, qfn in ppl_methods:
            logger.info(f"  Evaluating: {mname}")
            m = copy.deepcopy(model_orig)
            for li in args.layers:
                layer = m.model.layers[li]
                for mn_name in MODULES:
                    parts = mn_name.split(".")
                    mod = layer
                    for p in parts:
                        mod = getattr(mod, p)
                    w = mod.weight.data.float()
                    mod.weight.data = qfn(w).half()
            m = m.to(device)
            m.eval()
            t0 = time.time()
            ppl = eval_ppl(m, tokenizer, device, text)
            elapsed = time.time() - t0
            bits = bits_map.get(mname, 16.0) if mname != "FP16" else 16.0
            ppl_results.append({"method": mname, "ppl": ppl,
                                "bits": bits, "time": elapsed})
            logger.info(f"    {mname}: PPL={ppl:.4f} ({elapsed:.0f}s)")
            del m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del model_orig
        gc.collect()

        fp16_ppl = ppl_results[0]["ppl"]

        print(f"\n{'='*90}")
        print(f"PPL Comparison (layers {args.layers} quantized, rest FP16)")
        print(f"Theory: warp → uniform quant → inverse warp")
        print(f"{'='*90}")
        print(f"  {'Method':<35} {'PPL':>9} {'ΔPPL':>9} {'bits':>7} {'Time':>7}")
        print(f"  {'-'*75}")
        for r in ppl_results:
            delta = r["ppl"] - fp16_ppl
            ds = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
            print(f"  {r['method']:<35} {r['ppl']:9.4f} {ds:>9} "
                  f"{r['bits']:7.3f} {r['time']:6.0f}s")

        # ═══════ Part 3: Save results ═══════
        output = {
            "experiment": "warped_space_quantization",
            "model": args.model,
            "layers_quantized": args.layers,
            "group_size": gs,
            "mse_results": {k: {"avg_mse": float(np.mean(v)),
                                "vs_uniform": float(np.mean(v) / baseline_mse)}
                            for k, v in all_mse.items()},
            "ppl_results": ppl_results,
            "dist_analysis": dist_results if dist_results else None,
            "theory_notes": {
                "WSQ": "Gaussian CDF warp → uniform quant. Optimal iff weights ~ N(0,1)",
                "E-WSQ": "Empirical CDF warp. Oracle (free levels). Strictly optimal for any distribution",
                "Bennett": "c'(w) ∝ p(w)^{1/3}. Zador optimal under high-resolution assumption",
                "mu_law": "Logarithmic compression. Classic telecom, not distribution-matched",
                "Laplace": "Laplace CDF warp. Optimal iff weights ~ Laplace",
                "Tukey": "Parametric family. λ controls tail heaviness",
            },
        }

        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {args.output}")

    else:
        del model_orig
        gc.collect()

    print(f"\n{'='*90}")
    print("理论验证总结:")
    print("  1. WSQ (Gaussian CDF warp) vs Uniform: 验证 CDF 空间均匀量化的优越性")
    print("  2. E-WSQ (Empirical CDF) vs WSQ: 验证高斯假设的准确性")
    print("     如果 E-WSQ >> WSQ → 权重显著偏离正态, 值得研究自适应 WSQ")
    print("     如果 E-WSQ ≈ WSQ → 高斯假设足够好, WSQ 已近最优")
    print("  3. Bennett vs WSQ: 验证 p^{1/3} vs p 密度的差异")
    print("     理论上 Bennett 是高分辨率最优, 但 16 级别可能不够'高'")
    print("  4. μ-law: 验证固定非线性 vs 数据自适应的差距")
    print("  5. Laplace/Tukey: 验证分布族假设的影响")
    print(f"{'='*90}\n")


if __name__ == "__main__":
    main()
