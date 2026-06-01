"""敏感度分析 — 判断每层对量化的敏感程度.

提供多种分析方法:
1. 权重范数 (L2, Linf) — 快速, 无需 calib 数据
2. Outlier ratio — 快速, 无需 calib 数据
3. 激活值范围 — 需要 calib 数据做前向
4. KV head 方差 — 需要 calib 数据做前向
5. 单层量化 PPL delta — 最准确, 最慢
6. Hessian trace 近似 — Fisher information

综合加权得到 sensitivity_score, 输入 Planner。
"""

from __future__ import annotations

import logging
import math
from typing import Optional, TYPE_CHECKING

from ..config.schema import ModelArchConfig
from ..core.types import SensitivityProfile

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


# ============================================================
# 权重分析 (不需要 calib 数据)
# ============================================================

def analyze_weight_magnitude(model) -> list[dict[str, float]]:
    """分析每层权重的 L2 / Linf 范数."""
    import torch
    import torch.nn as nn

    results = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not any(k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"]):
            continue

        w = module.weight.data.float()
        l2 = torch.norm(w).item()
        linf = torch.max(torch.abs(w)).item()
        results.append({"name": name, "l2": l2, "linf": linf})

    return _group_by_layer(results)


def analyze_outlier_ratio(
    model, threshold_sigma: float = 3.0
) -> list[float]:
    """每层权重中超过 ±threshold_sigma 标准差的参数比例.

    高 outlier_ratio → 量化困难, 需要更高精度或 clipping。
    """
    import torch
    import torch.nn as nn

    layer_stats = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not any(k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj",
                                        "gate_proj", "up_proj", "down_proj"]):
            continue

        w = module.weight.data.float()
        mean = w.mean()
        std = w.std()
        if std > 0:
            outliers = ((w - mean).abs() > threshold_sigma * std).float().mean().item()
        else:
            outliers = 0.0
        layer_stats.append({"name": name, "outlier_ratio": outliers})

    return _group_by_layer_scalar(layer_stats, "outlier_ratio")


# ============================================================
# 激活分析 (需要 calib 数据前向)
# ============================================================

def analyze_activation_range(
    model,
    calib_dataloader,
    device: str = "cpu",
    max_batches: int = 8,
) -> list[dict[str, float]]:
    """每层激活值的 min / max / 99.9 percentile.

    通过 hook 在 calib 数据上采集每层输出激活的统计值。
    高动态范围 → 可能需要 SmoothQuant 或 per-channel scale。
    """
    import torch
    import torch.nn as nn

    activation_stats: dict[str, list] = {}
    hooks = []

    def _make_hook(name):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            activation_stats.setdefault(name, []).append(output.detach().cpu())
        return hook_fn

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(
            k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"]
        ):
            hooks.append(module.register_forward_hook(_make_hook(name)))

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(calib_dataloader):
            if i >= max_batches:
                break
            if isinstance(batch, dict):
                batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                model(**batch)
            else:
                model(batch.to(device))

    for h in hooks:
        h.remove()

    raw_results = []
    for name, tensors in activation_stats.items():
        all_vals = torch.cat([t.flatten() for t in tensors])
        raw_results.append({
            "name": name,
            "min": all_vals.min().item(),
            "max": all_vals.max().item(),
            "p999": torch.quantile(all_vals.float(), 0.999).item(),
        })

    return _group_by_layer_dict(raw_results)


def analyze_kv_head_variance(
    model,
    calib_dataloader,
    num_kv_heads: int,
    head_dim: int,
    device: str = "cpu",
    max_batches: int = 8,
) -> list[float]:
    """每层 KV cache 各 head 的统计离散度.

    高离散度 → per-head 量化优于 per-tensor。
    采集 k_proj 和 v_proj 的输出, reshape 到 [bs, seq, heads, dim],
    计算各 head 的方差的 coefficient of variation。
    """
    import torch
    import torch.nn as nn

    kv_outputs: dict[str, list] = {}
    hooks = []

    def _make_hook(name):
        def hook_fn(module, input, output):
            kv_outputs.setdefault(name, []).append(output.detach().cpu())
        return hook_fn

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(k in name for k in ["k_proj", "v_proj"]):
            hooks.append(module.register_forward_hook(_make_hook(name)))

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(calib_dataloader):
            if i >= max_batches:
                break
            if isinstance(batch, dict):
                batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
                model(**batch)
            else:
                model(batch.to(device))

    for h in hooks:
        h.remove()

    raw_results = []
    for name, tensors in kv_outputs.items():
        all_out = torch.cat(tensors, dim=0)  # [total_bs, seq, kv_heads * head_dim]
        try:
            reshaped = all_out.view(-1, num_kv_heads, head_dim)
            per_head_var = reshaped.var(dim=0).mean(dim=-1)  # [kv_heads]
            cv = per_head_var.std() / (per_head_var.mean() + 1e-8)
            raw_results.append({"name": name, "kv_variance": cv.item()})
        except RuntimeError:
            raw_results.append({"name": name, "kv_variance": 0.0})

    return _group_by_layer_scalar(raw_results, "kv_variance")


# ============================================================
# 单层量化 PPL delta (最准确, 最慢)
# ============================================================

def analyze_layer_ppl_delta(
    model,
    tokenizer,
    eval_texts: list[str],
    num_layers: int,
    target_bits: int = 4,
    device: str = "cpu",
) -> list[float]:
    """逐层量化后测 PPL 变化.

    对每层 i: 将该层量化到 target_bits → 测 PPL → 恢复。
    PPL delta 大 → 该层对量化敏感。
    """
    import torch
    import torch.nn as nn

    from ._ppl_utils import compute_ppl_on_texts

    baseline_ppl = compute_ppl_on_texts(model, tokenizer, eval_texts, device)
    deltas = []

    for layer_idx in range(num_layers):
        layer_modules = _get_layer_linears(model, layer_idx)
        saved_weights = {}

        # 量化
        for name, module in layer_modules:
            saved_weights[name] = module.weight.data.clone()
            module.weight.data = _simulate_quantize(module.weight.data, target_bits)

        # 测 PPL
        quant_ppl = compute_ppl_on_texts(model, tokenizer, eval_texts, device)
        delta = (quant_ppl - baseline_ppl) / baseline_ppl if baseline_ppl > 0 else 0

        # 恢复
        for name, module in layer_modules:
            module.weight.data = saved_weights[name]

        deltas.append(delta)
        logger.debug(f"Layer {layer_idx}: ppl_delta={delta:.6f}")

    return deltas


def _simulate_quantize(weight, bits: int):
    """模拟量化: 对称均匀量化 + 反量化."""
    import torch

    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    scale = weight.abs().max() / qmax if qmax > 0 else 1.0
    if scale == 0:
        return weight
    quantized = torch.clamp(torch.round(weight / scale), qmin, qmax)
    return quantized * scale


# ============================================================
# Hessian trace 近似 (Fisher information)
# ============================================================

def analyze_hessian_trace(
    model,
    calib_dataloader,
    device: str = "cpu",
    max_batches: int = 4,
) -> list[float]:
    """Fisher information 近似 Hessian trace.

    Fisher ≈ E[∇log p(y|x)²], 用 calib 数据的梯度平方均值近似。
    Hessian trace 大 → 该层参数对 loss 影响大 → 量化敏感。
    """
    grad_sq_sums: dict[str, float] = {}
    grad_counts: dict[str, int] = {}

    model.eval()
    for i, batch in enumerate(calib_dataloader):
        if i >= max_batches:
            break
        model.zero_grad()
        if isinstance(batch, dict):
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            outputs = model(**batch, labels=batch.get("input_ids"))
        else:
            batch = batch.to(device)
            outputs = model(batch, labels=batch)

        loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None and any(
                k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"]
            ):
                gsq = (param.grad ** 2).sum().item()
                grad_sq_sums[name] = grad_sq_sums.get(name, 0.0) + gsq
                grad_counts[name] = grad_counts.get(name, 0) + 1

    raw_results = []
    for name in grad_sq_sums:
        avg = grad_sq_sums[name] / max(grad_counts[name], 1)
        raw_results.append({"name": name, "hessian_trace": avg})

    return _group_by_layer_scalar(raw_results, "hessian_trace")


# ============================================================
# 综合评分
# ============================================================

def compute_sensitivity_score(
    weight_mag: list[dict[str, float]],
    outlier_ratios: list[float],
    activation_ranges: list[dict[str, float]],
    kv_variances: list[float],
    hessian_traces: Optional[list[float]] = None,
    ppl_deltas: Optional[list[float]] = None,
    weights: Optional[dict[str, float]] = None,
) -> list[SensitivityProfile]:
    """综合多项指标计算每层 sensitivity_score."""
    num_layers = len(weight_mag)

    # 如果有 ppl_delta 数据, 它的权重最大 (最准确)
    if ppl_deltas and any(d > 0 for d in ppl_deltas):
        w = weights or {
            "magnitude": 0.1, "outlier": 0.1, "activation": 0.1,
            "kv_variance": 0.1, "hessian": 0.1, "ppl_delta": 0.5,
        }
    elif hessian_traces and any(h > 0 for h in hessian_traces):
        w = weights or {
            "magnitude": 0.15, "outlier": 0.2, "activation": 0.15,
            "kv_variance": 0.15, "hessian": 0.35, "ppl_delta": 0.0,
        }
    else:
        w = weights or {
            "magnitude": 0.3, "outlier": 0.3, "activation": 0.2,
            "kv_variance": 0.2, "hessian": 0.0, "ppl_delta": 0.0,
        }

    def _safe_normalize(values):
        max_v = max(values) if values and max(values) > 0 else 1.0
        return [v / max_v for v in values]

    mag_norm = _safe_normalize([m["l2"] for m in weight_mag])
    out_norm = _safe_normalize(outlier_ratios)
    act_norm = _safe_normalize([a["p999"] - a["min"] for a in activation_ranges])
    kv_norm = _safe_normalize(kv_variances)
    hess_norm = _safe_normalize(hessian_traces) if hessian_traces else [0.0] * num_layers
    ppl_norm = _safe_normalize(ppl_deltas) if ppl_deltas else [0.0] * num_layers

    profiles = []
    for i in range(num_layers):
        score = (
            w.get("magnitude", 0) * mag_norm[i]
            + w.get("outlier", 0) * out_norm[i]
            + w.get("activation", 0) * act_norm[i]
            + w.get("kv_variance", 0) * kv_norm[i]
            + w.get("hessian", 0) * hess_norm[i]
            + w.get("ppl_delta", 0) * ppl_norm[i]
        )

        profiles.append(SensitivityProfile(
            layer_idx=i,
            weight_magnitude=weight_mag[i]["l2"],
            weight_linf=weight_mag[i]["linf"],
            outlier_ratio=outlier_ratios[i],
            activation_min=activation_ranges[i]["min"],
            activation_max=activation_ranges[i]["max"],
            activation_p999=activation_ranges[i]["p999"],
            kv_head_variance=kv_variances[i],
            hessian_trace=hessian_traces[i] if hessian_traces else 0.0,
            sensitivity_score=score,
        ))

    return profiles


# ============================================================
# SensitivityAnalyzer 封装
# ============================================================

class SensitivityAnalyzer:
    """封装完整的敏感度分析流程."""

    def analyze(
        self,
        model_config: ModelArchConfig,
        cluster_id: str,
        calib_data: Optional[list] = None,
    ) -> list[SensitivityProfile]:
        """运行全部分析.

        分三级, 根据可用资源逐步深入:
        Level 1: 仅权重统计 (无需 calib, 最快)
        Level 2: + 激活 + KV 分析 (需 calib 数据)
        Level 3: + Hessian + PPL delta (需梯度, 最慢)
        """
        model_path = model_config.model_name_or_path
        n = model_config.num_layers

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="cpu"
            )
        except Exception as e:
            logger.warning(f"Cannot load model for sensitivity: {e}. Using zero profiles.")
            return self._zero_profiles(n)

        # Level 1: 权重分析
        weight_mag = analyze_weight_magnitude(model)
        outliers = analyze_outlier_ratio(model)

        # 补齐到 num_layers
        weight_mag = _pad_to_layers(weight_mag, n, {"l2": 0.0, "linf": 0.0})
        outliers = _pad_to_layers_scalar(outliers, n, 0.0)

        # Level 2: 激活分析 (如果有 calib 数据)
        act_ranges = [{"min": 0.0, "max": 0.0, "p999": 0.0}] * n
        kv_vars = [0.0] * n
        hessian = None

        # Level 3 不在此默认执行, 由调用方显式调用

        return compute_sensitivity_score(
            weight_mag, outliers, act_ranges, kv_vars, hessian
        )

    def _zero_profiles(self, n: int) -> list[SensitivityProfile]:
        return [SensitivityProfile(layer_idx=i) for i in range(n)]


# ============================================================
# 辅助函数
# ============================================================

def _extract_layer_idx(name: str) -> int:
    """从 'model.layers.3.self_attn.q_proj' 提取 layer idx."""
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                continue
    return -1


def _group_by_layer(results: list[dict]) -> list[dict[str, float]]:
    """将 per-module 结果聚合到 per-layer (取均值)."""
    layer_data: dict[int, list[dict]] = {}
    for r in results:
        idx = _extract_layer_idx(r["name"])
        if idx >= 0:
            layer_data.setdefault(idx, []).append(r)

    grouped = []
    for idx in sorted(layer_data.keys()):
        items = layer_data[idx]
        avg_l2 = sum(it["l2"] for it in items) / len(items)
        max_linf = max(it["linf"] for it in items)
        grouped.append({"l2": avg_l2, "linf": max_linf})
    return grouped


def _group_by_layer_scalar(results: list[dict], key: str) -> list[float]:
    layer_data: dict[int, list[float]] = {}
    for r in results:
        idx = _extract_layer_idx(r["name"])
        if idx >= 0:
            layer_data.setdefault(idx, []).append(r[key])
    return [sum(v) / len(v) for _, v in sorted(layer_data.items())]


def _group_by_layer_dict(results: list[dict]) -> list[dict[str, float]]:
    layer_data: dict[int, list[dict]] = {}
    for r in results:
        idx = _extract_layer_idx(r["name"])
        if idx >= 0:
            layer_data.setdefault(idx, []).append(r)
    grouped = []
    for idx in sorted(layer_data.keys()):
        items = layer_data[idx]
        grouped.append({
            "min": min(it["min"] for it in items),
            "max": max(it["max"] for it in items),
            "p999": max(it["p999"] for it in items),
        })
    return grouped


def _get_layer_linears(model, layer_idx: int) -> list:
    results = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and f"layers.{layer_idx}." in name:
            results.append((name, module))
    return results


def _pad_to_layers(data: list, n: int, default) -> list:
    if len(data) >= n:
        return data[:n]
    return data + [default] * (n - len(data))


def _pad_to_layers_scalar(data: list, n: int, default: float) -> list:
    if len(data) >= n:
        return data[:n]
    return data + [default] * (n - len(data))
