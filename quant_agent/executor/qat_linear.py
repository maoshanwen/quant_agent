"""WSQ fake-quant Linear + LoRA for quantization-aware training (QAT).

LoRA-QAT strategy:
  - Freeze the base weight of every target Linear.
  - In the forward pass apply WSQ fake-quant (straight-through estimator) to the
    base weight, so the model sees the *exact* deployment-time quantization error.
  - Train only small LoRA adapters that learn to compensate for that error.

This is the core of "quant agent gets better with use": the deployed artifact is
a WSQ-quantized base plus a tiny FP LoRA adapter (export mode ``adapter``), or the
LoRA can be merged and re-quantized to a pure WSQ model (export mode ``merge_requant``).
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..atomic.ops import AtomicOps
from ..atomic.packed_linear import replace_module
from ..core.types import AtomicQuantPlan

logger = logging.getLogger(__name__)

_LINEAR_KEYS = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
# Layer-plan method names that map to WSQ (Lloyd-Max) quantization.
_WSQ_METHODS = ("wsq", "nf4")


class WSQFakeQuantLinear(nn.Module):
    """A Linear whose frozen weight is WSQ fake-quantized (STE) plus a LoRA path."""

    def __init__(
        self,
        base: nn.Linear,
        bits: int,
        group_size: int = 128,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.bits = int(bits)
        self.group_size = int(group_size)

        # Frozen base weight/bias (kept in the base dtype, e.g. fp16/bf16).
        self.weight = nn.Parameter(base.weight.data.clone(), requires_grad=False)
        if base.bias is not None:
            self.bias = nn.Parameter(base.bias.data.clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        # Trainable LoRA adapters (fp32 for stability; cast to activation dtype
        # in forward). lora_B is zero-initialized so the initial delta is 0.
        self.lora_rank = int(lora_rank)
        self.lora_scaling = lora_alpha / max(lora_rank, 1)
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.lora_rank, self.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.lora_rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_fq = AtomicOps.fake_quantize_wsq_ste(self.weight, self.bits, self.group_size)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x, w_fq.to(x.dtype), bias)

        lora = self.lora_dropout(x)
        lora = F.linear(lora, self.lora_A.to(x.dtype))   # [..., r]
        lora = F.linear(lora, self.lora_B.to(x.dtype))   # [..., out]
        return out + lora * self.lora_scaling

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """base_weight + LoRA delta, in the base dtype (for merge_requant export)."""
        delta = (self.lora_B @ self.lora_A) * self.lora_scaling
        return self.weight + delta.to(self.weight.dtype)


def _get_decoder_layers(model) -> list:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    raise ValueError("Cannot find decoder layers in model architecture")


def replace_linears_with_qat(
    model,
    plan: Optional[AtomicQuantPlan],
    cfg,
) -> int:
    """Replace target Linear modules with :class:`WSQFakeQuantLinear`.

    Uses the per-layer ``base_bits`` from ``plan`` when provided; otherwise falls
    back to ``cfg.qat_target_bits`` (or 4). Layers whose plan keeps FP16
    (``base_bits >= 16``) or uses a non-WSQ/uniform method are left untouched.

    Returns the number of Linear modules replaced.
    """
    default_bits = getattr(cfg, "qat_target_bits", None) or 4
    group_size = 128

    plan_by_layer: dict[int, object] = {}
    if plan is not None and plan.layers:
        plan_by_layer = {l.layer_idx: l for l in plan.layers}

    decoder_layers = _get_decoder_layers(model)
    n_replaced = 0

    for layer_idx, layer in enumerate(decoder_layers):
        lp = plan_by_layer.get(layer_idx)
        bits = default_bits
        method = "nf4"
        if lp is not None:
            bits = lp.base_bits
            method = lp.method

        # Skip layers kept at FP16, or quantized with methods we don't fake-quant here.
        if bits >= 16 or method not in (_WSQ_METHODS + ("uniform",)):
            continue

        targets = [
            name
            for name, module in layer.named_modules()
            if isinstance(module, nn.Linear) and any(k in name for k in _LINEAR_KEYS)
        ]
        for name in targets:
            module = layer.get_submodule(name)
            new_module = WSQFakeQuantLinear(
                module,
                bits=bits,
                group_size=group_size,
                lora_rank=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
            )
            new_module = new_module.to(module.weight.device)
            replace_module(layer, name, new_module)
            n_replaced += 1

    logger.info(
        "replace_linears_with_qat: replaced %d Linear modules "
        "(default_bits=%d, plan_layers=%d)",
        n_replaced, default_bits, len(plan_by_layer),
    )
    return n_replaced


def freeze_base_train_lora(model) -> tuple[int, int]:
    """Freeze everything except LoRA adapters. Returns (trainable, total) params."""
    for param in model.parameters():
        param.requires_grad = False
    trainable = 0
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad = True
            trainable += param.numel()
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "freeze_base_train_lora: trainable=%d / total=%d (%.4f%%)",
        trainable, total, 100 * trainable / max(total, 1),
    )
    return trainable, total


def merge_and_restore_linears(model) -> int:
    """Replace each WSQFakeQuantLinear with a plain nn.Linear holding merged weights.

    Used for ``merge_requant`` export: the merged (base + LoRA) FP weights are then
    re-quantized by the normal AtomicQuantizer WSQ path downstream.
    Returns the number of modules restored.
    """
    decoder_layers = _get_decoder_layers(model)
    n_restored = 0
    for layer in decoder_layers:
        targets = [
            name
            for name, module in layer.named_modules()
            if isinstance(module, WSQFakeQuantLinear)
        ]
        for name in targets:
            qat = layer.get_submodule(name)
            linear = nn.Linear(
                qat.in_features, qat.out_features,
                bias=qat.bias is not None,
            )
            linear.weight = nn.Parameter(qat.merged_weight().clone())
            if qat.bias is not None:
                linear.bias = nn.Parameter(qat.bias.data.clone())
            linear = linear.to(qat.weight.device, qat.weight.dtype)
            replace_module(layer, name, linear)
            n_restored += 1
    logger.info("merge_and_restore_linears: restored %d Linear modules", n_restored)
    return n_restored
