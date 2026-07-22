"""原子量化算子 — 神经元/通道级量化执行.

三种量化模式:
1. uniform: 标准 RTN, 所有神经元相同 bits (部署默认)
2. neuron_mixed: 不同神经元不同 bits (探索模式, 部署时退化为 uniform + 少量 high_bits)
3. outlier_split: 异常值行单独高精度, 其余低精度 (补偿模式)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .primitives import OutlierMap

import torch as _torch

import math as _math

# 4-bit (16 level) WSQ levels — QLoRA NF4 constants, kept for backward compat so
# existing 4-bit results are unchanged. 2/3-bit levels are computed via Lloyd-Max.
WSQ_LEVELS = _torch.tensor([
    -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
])
WSQ_BOUNDS = (WSQ_LEVELS[:-1] + WSQ_LEVELS[1:]) / 2


def _gaussian_lloyd_max_levels(n_levels: int, iters: int = 300, grid: int = 40000) -> "_torch.Tensor":
    """Lloyd-Max optimal quantization levels for N(0,1), normalized to [-1, 1].

    Standard Lloyd-Max iteration on a discretized standard normal:
      - boundary b_k = (r_k + r_{k+1}) / 2
      - level    r_k = E[x | x in cell_k]   (conditional mean / centroid)
    """
    x = _torch.linspace(-8.0, 8.0, grid, dtype=_torch.float64)
    dx = x[1] - x[0]
    mass = _torch.exp(-0.5 * x * x) / _math.sqrt(2 * _math.pi) * dx  # prob mass per grid pt
    cdf = _torch.cumsum(mass, dim=0)
    cdf = cdf / cdf[-1]
    q = (_torch.arange(n_levels, dtype=_torch.float64) + 0.5) / n_levels
    levels = x[_torch.searchsorted(cdf, q)].clone()
    for _ in range(iters):
        bounds = (levels[:-1] + levels[1:]) / 2
        cell = _torch.bucketize(x, bounds)
        new = levels.clone()
        for k in range(n_levels):
            m = mass[cell == k]
            if m.sum() > 0:
                new[k] = (x[cell == k] * m).sum() / m.sum()
        if _torch.allclose(new, levels, atol=1e-10):
            levels = new
            break
        levels = new
    levels = levels / levels.abs().max()
    return levels.to(_torch.float32)


_WSQ_LEVEL_CACHE: dict = {4: WSQ_LEVELS}


def wsq_levels(bits: int) -> "_torch.Tensor":
    """Cached WSQ (Lloyd-Max) levels for a given bit-width. 4-bit = NF4 constants."""
    if bits not in _WSQ_LEVEL_CACHE:
        _WSQ_LEVEL_CACHE[bits] = _gaussian_lloyd_max_levels(1 << bits)
    return _WSQ_LEVEL_CACHE[bits]


@dataclass
class QuantizedWeight:
    """量化后的权重表示."""

    data: torch.Tensor               # 量化后的整数权重
    scales: torch.Tensor             # 缩放因子
    zeros: Optional[torch.Tensor]    # 零点 (非对称量化时)
    bits_map: Optional[torch.Tensor] # [out_features] 每个神经元的 bits (mixed 模式)
    group_size: int = 128
    original_shape: tuple = ()
    metadata: dict = field(default_factory=dict)


class AtomicOps:
    """原子量化算子 — 纯 tensor 运算."""

    @staticmethod
    def quantize_uniform(
        weight: torch.Tensor,
        bits: int = 4,
        group_size: int = 128,
        symmetric: bool = True,
    ) -> QuantizedWeight:
        """标准 RTN 量化 — 所有神经元相同 bits."""
        import torch

        w = weight.detach().float()
        out_features, in_features = w.shape

        if group_size <= 0 or group_size >= in_features:
            return AtomicOps._quantize_per_channel(w, bits, symmetric)

        n_groups = (in_features + group_size - 1) // group_size
        padded = in_features if in_features % group_size == 0 else n_groups * group_size
        if padded > in_features:
            w = torch.nn.functional.pad(w, (0, padded - in_features))

        w_grouped = w.reshape(out_features, n_groups, group_size)

        if symmetric:
            qmax = (1 << (bits - 1)) - 1
            qmin = -(1 << (bits - 1))
            scales = w_grouped.abs().amax(dim=2) / qmax
            scales = torch.clamp(scales, min=1e-8)
            quantized = torch.clamp(
                torch.round(w_grouped / scales.unsqueeze(2)), qmin, qmax
            )
            zeros = None
        else:
            qmax = (1 << bits) - 1
            w_min = w_grouped.amin(dim=2)
            w_max = w_grouped.amax(dim=2)
            scales = (w_max - w_min) / qmax
            scales = torch.clamp(scales, min=1e-8)
            zeros = torch.round(-w_min / scales)
            quantized = torch.clamp(
                torch.round(w_grouped / scales.unsqueeze(2) + zeros.unsqueeze(2)),
                0, qmax,
            )

        quantized = quantized.reshape(out_features, -1)[:, :in_features]

        return QuantizedWeight(
            data=quantized.to(torch.int8 if bits <= 8 else torch.int16),
            scales=scales,
            zeros=zeros,
            bits_map=None,
            group_size=group_size,
            original_shape=weight.shape,
            metadata={"bits": bits, "symmetric": symmetric, "method": "uniform"},
        )

    @staticmethod
    def quantize_wsq(
        weight: torch.Tensor,
        bits: int = 4,
        group_size: int = 128,
    ) -> QuantizedWeight:
        """WSQ 量化 — Lloyd-Max 最优非均匀 16 级别 (Warped-Space Quantization)."""
        import torch

        w = weight.detach().float()
        out_features, in_features = w.shape

        n_groups = (in_features + group_size - 1) // group_size
        padded = in_features if in_features % group_size == 0 else n_groups * group_size
        if padded > in_features:
            w = torch.nn.functional.pad(w, (0, padded - in_features))

        w_grouped = w.reshape(out_features, n_groups, group_size)

        amax = w_grouped.abs().amax(dim=2)
        amax = torch.clamp(amax, min=1e-8)
        wn = w_grouped / amax.unsqueeze(2)

        levels = wsq_levels(bits).to(w.device)
        bounds = ((levels[:-1] + levels[1:]) / 2).contiguous()
        indices = torch.searchsorted(bounds, wn.contiguous())

        indices = indices.reshape(out_features, -1)[:, :in_features]

        return QuantizedWeight(
            data=indices.to(torch.int8),
            scales=amax,
            zeros=None,
            bits_map=None,
            group_size=group_size,
            original_shape=weight.shape,
            metadata={"bits": bits, "symmetric": True, "method": "wsq"},
        )

    # Backward-compat alias: pre-rename models store method="nf4" and older callers
    # (run_nf4_quant.py, quantizer.py) call quantize_nf4. WSQ == NF4-style Lloyd-Max.
    quantize_nf4 = quantize_wsq

    @staticmethod
    def fake_quantize_wsq_ste(
        weight: "torch.Tensor",
        bits: int = 4,
        group_size: int = 128,
    ) -> "torch.Tensor":
        """WSQ fake-quant with a straight-through estimator (for QAT).

        Forward: real WSQ quantize->dequantize, introducing the exact
        deployment-time quantization error. Backward: identity, so upstream
        parameters (LoRA adapters / weights) can learn to compensate for the
        WSQ error. The training-time grid equals the deployment grid because
        this reuses ``quantize_wsq`` / ``wsq_levels``.
        """
        import torch

        qw = AtomicOps.quantize_wsq(weight, bits=bits, group_size=group_size)
        w_deq = AtomicOps.dequantize(qw).to(weight.dtype).to(weight.device)
        return weight + (w_deq - weight).detach()

    @staticmethod
    def _quantize_per_channel(
        w: torch.Tensor,
        bits: int,
        symmetric: bool,
    ) -> QuantizedWeight:
        """Per-channel (group_size = -1) 量化."""
        import torch

        if symmetric:
            qmax = (1 << (bits - 1)) - 1
            qmin = -(1 << (bits - 1))
            scales = w.abs().amax(dim=1) / qmax
            scales = torch.clamp(scales, min=1e-8)
            quantized = torch.clamp(
                torch.round(w / scales.unsqueeze(1)), qmin, qmax
            )
            zeros = None
        else:
            qmax = (1 << bits) - 1
            w_min = w.amin(dim=1)
            w_max = w.amax(dim=1)
            scales = (w_max - w_min) / qmax
            scales = torch.clamp(scales, min=1e-8)
            zeros = torch.round(-w_min / scales)
            quantized = torch.clamp(
                torch.round(w / scales.unsqueeze(1) + zeros.unsqueeze(1)),
                0, qmax,
            )

        return QuantizedWeight(
            data=quantized.to(torch.int8 if bits <= 8 else torch.int16),
            scales=scales,
            zeros=zeros,
            bits_map=None,
            group_size=-1,
            original_shape=w.shape,
            metadata={"bits": bits, "symmetric": symmetric, "method": "per_channel"},
        )

    @staticmethod
    def quantize_neuron_mixed(
        weight: torch.Tensor,
        neuron_bits_map: torch.Tensor,
        group_size: int = 128,
        symmetric: bool = True,
    ) -> QuantizedWeight:
        """神经元混合精度量化 — 每个输出神经元可以有不同 bits.

        探索模式: neuron_bits_map 包含多种 bits 值。
        部署模式: 大部分是 low_bits, 少数是 high_bits。
        """
        import torch

        w = weight.detach().float()
        out_features, in_features = w.shape
        unique_bits = neuron_bits_map.unique().tolist()

        result_rows = []
        all_scales = []

        for bits_val in sorted(unique_bits):
            bits_val = int(bits_val)
            row_mask = neuron_bits_map == bits_val
            if not row_mask.any():
                continue

            sub_weight = w[row_mask]
            sub_q = AtomicOps.quantize_uniform(sub_weight, bits_val, group_size, symmetric)

            indices = row_mask.nonzero(as_tuple=True)[0]
            for i, idx in enumerate(indices):
                if sub_q.group_size == -1:
                    scale_row = sub_q.scales[i].reshape(1)
                elif sub_q.scales.dim() > 1:
                    scale_row = sub_q.scales[i]
                else:
                    scale_row = sub_q.scales.reshape(1)
                result_rows.append((idx.item(), sub_q.data[i], scale_row))

        result_rows.sort(key=lambda x: x[0])
        data = torch.stack([r[1] for r in result_rows])
        scales = torch.stack([r[2] for r in result_rows])

        return QuantizedWeight(
            data=data,
            scales=scales,
            zeros=None,
            bits_map=neuron_bits_map.clone(),
            group_size=group_size,
            original_shape=weight.shape,
            metadata={"method": "neuron_mixed", "symmetric": symmetric,
                       "unique_bits": sorted(unique_bits)},
        )

    @staticmethod
    def quantize_with_outlier_split(
        weight: torch.Tensor,
        outlier_mask: torch.BoolTensor,
        base_bits: int = 4,
        outlier_bits: int = 8,
        group_size: int = 128,
        symmetric: bool = True,
    ) -> QuantizedWeight:
        """异常值分离量化 — outlier 行高精度, 其余低精度."""
        import torch

        bits_map = torch.full((weight.shape[0],), base_bits, dtype=torch.long)
        bits_map[outlier_mask] = outlier_bits

        return AtomicOps.quantize_neuron_mixed(
            weight, bits_map, group_size, symmetric,
        )

    @staticmethod
    def dequantize(qweight: QuantizedWeight) -> torch.Tensor:
        """反量化 — 重建近似 FP tensor, 用于误差测量."""
        import torch

        data = qweight.data.float()
        scales = qweight.scales.float()
        method = qweight.metadata.get("method", "uniform")
        symmetric = qweight.metadata.get("symmetric", True)

        if method == "neuron_mixed":
            return AtomicOps._dequantize_mixed(qweight)

        if method in ("wsq", "nf4"):
            levels = wsq_levels(qweight.metadata.get("bits", 4)).to(data.device)
            out_features = qweight.original_shape[0]
            in_features = qweight.original_shape[1]
            gs = qweight.group_size
            n_groups = scales.shape[1] if scales.dim() > 1 else 1

            idx_grouped = data[:, :n_groups * gs].reshape(out_features, n_groups, gs).long()
            result = levels[idx_grouped] * scales.unsqueeze(2)
            result = result.reshape(out_features, -1)[:, :in_features]
            return result

        if qweight.group_size == -1:
            if symmetric:
                result = data * scales.unsqueeze(1)
            else:
                zeros = qweight.zeros.float()
                result = (data - zeros.unsqueeze(1)) * scales.unsqueeze(1)
        else:
            out_features = qweight.original_shape[0]
            in_features = qweight.original_shape[1]
            gs = qweight.group_size
            n_groups = scales.shape[1] if scales.dim() > 1 else 1

            data_grouped = data[:, :n_groups * gs].reshape(out_features, n_groups, gs)

            if symmetric:
                result = data_grouped * scales.unsqueeze(2)
            else:
                zeros = qweight.zeros.float()
                result = (data_grouped - zeros.unsqueeze(2)) * scales.unsqueeze(2)

            result = result.reshape(out_features, -1)[:, :in_features]

        awq_scale = qweight.metadata.get('awq_scale')
        if awq_scale is not None:
            import torch
            if not isinstance(awq_scale, torch.Tensor):
                awq_scale = torch.tensor(awq_scale)
            result = result / awq_scale.to(result.device).unsqueeze(0)

        return result

    @staticmethod
    def _dequantize_mixed(qweight: QuantizedWeight) -> torch.Tensor:
        """反量化混合精度权重."""
        import torch

        bits_map = qweight.bits_map
        unique_bits = bits_map.unique().tolist()
        out_features, in_features = qweight.original_shape
        device = qweight.data.device
        bits_map = bits_map.to(device)
        result = torch.zeros(out_features, in_features, dtype=torch.float32, device=device)

        for bits_val in unique_bits:
            bits_val = int(bits_val)
            row_mask = bits_map == bits_val
            indices = row_mask.nonzero(as_tuple=True)[0]

            sub_data = qweight.data[indices].float()
            sub_scales = qweight.scales[indices].float()

            if qweight.group_size == -1 or (sub_scales.dim() > 1 and sub_scales.shape[1] == 1) or sub_scales.dim() == 1:
                if sub_scales.dim() == 1:
                    result[indices] = sub_data[:, :in_features] * sub_scales.unsqueeze(1)
                else:
                    result[indices] = sub_data[:, :in_features] * sub_scales
            else:
                gs = qweight.group_size
                n_groups = sub_scales.shape[1] if sub_scales.dim() > 1 else 1
                sub_grouped = sub_data[:, :n_groups * gs].reshape(len(indices), n_groups, gs)
                deq = sub_grouped * sub_scales.unsqueeze(2)
                result[indices] = deq.reshape(len(indices), -1)[:, :in_features]

        awq_scale = qweight.metadata.get('awq_scale')
        if awq_scale is not None:
            if not isinstance(awq_scale, torch.Tensor):
                awq_scale = torch.tensor(awq_scale)
            result = result / awq_scale.to(result.device).unsqueeze(0)

        return result

    @staticmethod
    def compute_quantization_error(
        weight: torch.Tensor,
        qweight: QuantizedWeight,
    ) -> dict[str, float]:
        """计算量化误差指标."""
        import torch

        w_fp = weight.detach().float()
        w_deq = AtomicOps.dequantize(qweight)

        diff = w_fp - w_deq
        mse = (diff ** 2).mean().item()

        fp_flat = w_fp.flatten()
        deq_flat = w_deq.flatten()
        cos = torch.nn.functional.cosine_similarity(
            fp_flat.unsqueeze(0), deq_flat.unsqueeze(0),
        ).item()

        relative_error = diff.norm().item() / (w_fp.norm().item() + 1e-8)

        per_neuron_mse = (diff ** 2).mean(dim=1)

        return {
            "mse": mse,
            "cosine_similarity": cos,
            "relative_error": relative_error,
            "max_neuron_mse": per_neuron_mse.max().item(),
            "mean_neuron_mse": per_neuron_mse.mean().item(),
        }
