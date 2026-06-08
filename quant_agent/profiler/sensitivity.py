"""敏感度分析 — 判断每层对量化的敏感程度.

使用 Observer 模式统一统计收集:
- Level 1: MagnitudeObserver + OutlierObserver (无需 calib, 最快)
- Level 2: + MinMaxObserver + KVVarianceObserver (需 calib 数据)
- Level 3: + HessianObserver + PPL delta (需梯度/多次前向, 最慢)

综合加权得到 sensitivity_score, 输入 Planner。
"""

from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from ..config.schema import ModelArchConfig
from ..core.types import SensitivityProfile
from .observer_base import Observer

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)

_LINEAR_KEYS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _is_target_linear(name: str) -> bool:
    return any(k in name for k in _LINEAR_KEYS)


def _extract_layer_idx(name: str) -> int:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                continue
    return -1


# ============================================================
# Observer-based 分析
# ============================================================

def _collect_weight_stats(model) -> tuple[list[dict[str, float]], list[float]]:
    """Level 1: 用 MagnitudeObserver + OutlierObserver 分析权重."""
    import torch.nn as nn

    mag_obs = Observer.create("magnitude")
    out_obs = Observer.create("outlier")

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _is_target_linear(name):
            mag_obs.update(module.weight.data, name)
            out_obs.update(module.weight.data, name)

    mag_stats = mag_obs.get_statistics()
    out_stats = out_obs.get_statistics()

    return (
        _group_by_layer(
            [{"name": n, **v} for n, v in mag_stats.items()]
        ),
        _group_by_layer_scalar(
            [{"name": n, "outlier_ratio": v} for n, v in out_stats.items()],
            "outlier_ratio",
        ),
    )


def _collect_activation_stats(
    model,
    calib_dataloader,
    device: str = "cpu",
    max_batches: int = 8,
) -> list[dict[str, float]]:
    """Level 2: 用 MinMaxObserver 收集激活 min/max/p999."""
    import torch
    import torch.nn as nn

    obs = Observer.create("min_max")
    hooks = []

    def _make_hook(name):
        def hook_fn(module, input, output):
            out = output[0] if isinstance(output, tuple) else output
            obs.update(out, name)
        return hook_fn

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _is_target_linear(name):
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

    stats = obs.get_statistics()
    return _group_by_layer_dict([{"name": n, **v} for n, v in stats.items()])


def _collect_kv_stats(
    model,
    calib_dataloader,
    num_kv_heads: int,
    head_dim: int,
    device: str = "cpu",
    max_batches: int = 8,
) -> list[float]:
    """Level 2: 用 KVVarianceObserver 收集 KV head 离散度."""
    import torch
    import torch.nn as nn

    obs = Observer.create("kv_variance", num_kv_heads=num_kv_heads, head_dim=head_dim)
    hooks = []

    def _make_hook(name):
        def hook_fn(module, input, output):
            obs.update(output, name)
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

    stats = obs.get_statistics()
    return _group_by_layer_scalar(
        [{"name": n, "kv_variance": v} for n, v in stats.items()],
        "kv_variance",
    )


def _collect_hessian_stats(
    model,
    calib_dataloader,
    device: str = "cpu",
    max_batches: int = 4,
    offload_to_cpu: bool = True,
) -> list[float]:
    """Level 3: 用 HessianObserver 累积 Hessian trace."""
    import torch
    import torch.nn as nn

    obs = Observer.create("hessian", offload_to_cpu=offload_to_cpu)
    hooks = []

    def _make_hook(name):
        def hook_fn(module, input, output):
            x = input[0] if isinstance(input, tuple) else input
            obs.update(x, name)
        return hook_fn

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _is_target_linear(name):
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

    stats = obs.get_statistics()
    return _group_by_layer_scalar(
        [{"name": n, "hessian_trace": v["trace"]} for n, v in stats.items()],
        "hessian_trace",
    )


# ============================================================
# 单层量化 PPL delta (保留 — 不适合 Observer 模式)
# ============================================================

def analyze_layer_ppl_delta(
    model,
    tokenizer,
    eval_texts: list[str],
    num_layers: int,
    target_bits: int = 4,
    device: str = "cpu",
) -> list[float]:
    """逐层量化后测 PPL 变化."""
    import torch
    import torch.nn as nn

    from ._ppl_utils import compute_ppl_on_texts

    baseline_ppl = compute_ppl_on_texts(model, tokenizer, eval_texts, device)
    deltas = []

    for layer_idx in range(num_layers):
        layer_modules = _get_layer_linears(model, layer_idx)
        saved_weights = {}

        for name, module in layer_modules:
            saved_weights[name] = module.weight.data.clone()
            module.weight.data = _simulate_quantize(module.weight.data, target_bits)

        quant_ppl = compute_ppl_on_texts(model, tokenizer, eval_texts, device)
        delta = (quant_ppl - baseline_ppl) / baseline_ppl if baseline_ppl > 0 else 0

        for name, module in layer_modules:
            module.weight.data = saved_weights[name]

        deltas.append(delta)
        logger.debug(f"Layer {layer_idx}: ppl_delta={delta:.6f}")

    return deltas


def _simulate_quantize(weight, bits: int):
    import torch

    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    scale = weight.abs().max() / qmax if qmax > 0 else 1.0
    if scale == 0:
        return weight
    quantized = torch.clamp(torch.round(weight / scale), qmin, qmax)
    return quantized * scale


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
    """封装完整的敏感度分析流程 — 基于 Observer 模式."""

    def analyze(
        self,
        model_config: ModelArchConfig,
        cluster_id: str,
        calib_data: Optional[list] = None,
        level: int = 1,
    ) -> list[SensitivityProfile]:
        """运行分析.

        Level 1: 仅权重统计 (MagnitudeObserver + OutlierObserver)
        Level 2: + 激活 + KV (MinMaxObserver + KVVarianceObserver)
        Level 3: + Hessian (HessianObserver)
        """
        model_path = model_config.model_name_or_path
        n = model_config.num_layers

        # 确保 observer 已注册
        import quant_agent.profiler.observers  # noqa: F401

        try:
            import torch
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="cpu"
            )
        except Exception as e:
            logger.warning(f"Cannot load model for sensitivity: {e}. Using zero profiles.")
            return self._zero_profiles(n)

        weight_mag, outliers = _collect_weight_stats(model)
        weight_mag = _pad_to_layers(weight_mag, n, {"l2": 0.0, "linf": 0.0})
        outliers = _pad_to_layers_scalar(outliers, n, 0.0)

        act_ranges = [{"min": 0.0, "max": 0.0, "p999": 0.0}] * n
        kv_vars = [0.0] * n
        hessian = None

        if level >= 2 and calib_data:
            act_ranges = _collect_activation_stats(model, calib_data)
            act_ranges = _pad_to_layers(act_ranges, n, {"min": 0.0, "max": 0.0, "p999": 0.0})

            num_kv = getattr(model_config, "num_kv_heads", 8)
            head_d = getattr(model_config, "head_dim", 128)
            kv_vars = _collect_kv_stats(model, calib_data, num_kv, head_d)
            kv_vars = _pad_to_layers_scalar(kv_vars, n, 0.0)

        if level >= 3 and calib_data:
            hessian = _collect_hessian_stats(model, calib_data)
            hessian = _pad_to_layers_scalar(hessian, n, 0.0)

        return compute_sensitivity_score(weight_mag, outliers, act_ranges, kv_vars, hessian)

    def _zero_profiles(self, n: int) -> list[SensitivityProfile]:
        return [SensitivityProfile(layer_idx=i) for i in range(n)]


# ============================================================
# 辅助函数
# ============================================================

def _group_by_layer(results: list[dict]) -> list[dict[str, float]]:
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
    import torch.nn as nn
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
