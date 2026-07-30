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
from ..atomic.hadamard import random_hadamard_matrix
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


# ── Rotation + VQ fake-quant for QAT (§3.4 unified: geometric warp + dD lattice) ──
_H_CACHE: dict = {}


def _hadamard(dim: int, seed: int, device, dtype):
    # NOTE: device.type is "cuda" for both cuda:0 and cuda:1, which causes
    # cross-device errors in multi-GPU training. Use index to distinguish.
    dev_key = device.index if device.type == "cuda" else device.type
    key = (dim, seed, dev_key)
    H = _H_CACHE.get(key)
    if H is None:
        H = random_hadamard_matrix(dim, seed=seed).to(device, dtype)
        _H_CACHE[key] = H
    return H


def _vq_assign(x: torch.Tensor, C: torch.Tensor, chunk: int = 0) -> torch.Tensor:
    """Nearest-centroid index, chunked to save memory. x:[N,d] C:[K,d] -> [N].

    Chunk auto-scales with K so the cdist matrix stays ~1GB regardless of codebook
    size (critical for large d: K=2^(bits*d) can reach 65536 at d=8).
    """
    K = C.shape[0]
    if chunk <= 0:
        chunk = max(2048, (1 << 28) // max(K, 1))
    a = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    for s in range(0, x.shape[0], chunk):
        a[s:s + chunk] = torch.cdist(x[s:s + chunk], C).argmin(1)
    return a


def _kmeans_fit(x: torch.Tensor, K: int, iters: int = 12, seed: int = 0,
                max_fit: int = 0) -> torch.Tensor:
    """Fit K centroids on a subsample. x:[N,d] -> C:[K,d].

    ``max_fit`` auto-scales with K (>= 16 points/centroid) so large codebooks are
    not degenerate; falls back to >=200000 for small K.
    """
    if max_fit <= 0:
        max_fit = max(200000, K * 16)
    N = x.shape[0]
    g = torch.Generator(device=x.device); g.manual_seed(seed)
    xf = x[torch.randperm(N, generator=g, device=x.device)[:max_fit]] if N > max_fit else x
    C = xf[torch.randperm(xf.shape[0], generator=g, device=x.device)[:K]].clone()
    for _ in range(iters):
        a = _vq_assign(xf, C)
        C_new = torch.zeros_like(C)
        cnt = torch.zeros(K, device=x.device, dtype=C.dtype)
        C_new.index_add_(0, a, xf)
        cnt.index_add_(0, a, torch.ones(xf.shape[0], device=x.device, dtype=C.dtype))
        mask = cnt > 0
        C_new[mask] = C_new[mask] / cnt[mask].unsqueeze(1)
        C_new[~mask] = C[~mask]
        C = C_new
    return C


@torch.no_grad()
def rot_vq_dequantize(weight: torch.Tensor, bits: int, vq_dim: int,
                      group_size: int = 128, seed: int = 0,
                      iters: int = 12) -> torch.Tensor:
    """Rotation + dD VQ codebook fake-quant, returning the dequantized weight in the
    original (un-rotated) space. W@H^T -> per-group amax norm -> k-means codebook
    (K=2^(bits*vq_dim)) -> deq @ H. Matches scripts/make_wsq_rot_vq_fakequant.py.
    """
    w = weight.detach().float()
    o0, i0 = w.shape
    H = _hadamard(i0, seed, w.device, w.dtype)
    w = w @ H.t()
    n_groups = (i0 + group_size - 1) // group_size
    padded = i0 if i0 % group_size == 0 else n_groups * group_size
    if padded > i0:
        w = torch.nn.functional.pad(w, (0, padded - i0))
    wg = w.reshape(o0, -1, group_size)
    amax = wg.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
    wn = wg / amax
    flat = wn.reshape(-1)
    npad = (vq_dim - flat.numel() % vq_dim) % vq_dim
    if npad:
        flat = torch.nn.functional.pad(flat, (0, npad))
    vecs = flat.reshape(-1, vq_dim)
    K = 1 << (bits * vq_dim)
    C = _kmeans_fit(vecs, K, iters=iters, seed=seed)
    a = _vq_assign(vecs, C)
    q = C[a].reshape(-1)
    if npad:
        q = q[:-npad]
    wn_q = q.reshape(o0, -1, group_size)
    return ((wn_q * amax).reshape(o0, -1)[:, :i0] @ H).to(weight.dtype)


class RotVQFakeQuantLinear(WSQFakeQuantLinear):
    """rot+VQ fake-quant base (precomputed & frozen) + LoRA.

    Because the base is frozen, the rot+VQ dequantized weight is constant; we
    precompute it once (avoiding a per-step rotation matmul) and store it as the
    frozen ``weight``. The original FP base is kept on CPU only for merge_requant
    export (``merged_weight`` = original + LoRA delta, re-quantized downstream).
    """

    def __init__(
        self,
        base: nn.Linear,
        bits: int,
        vq_dim: int = 4,
        group_size: int = 128,
        seed: int = 0,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        precomputed_weight: Optional[torch.Tensor] = None,
    ) -> None:
        nn.Module.__init__(self)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.vq_dim = int(vq_dim)
        self.seed = int(seed)

        # Precompute rot+VQ dequantized base (frozen) -> the forward weight.
        if precomputed_weight is not None:
            w_fq = precomputed_weight
        else:
            w_fq = rot_vq_dequantize(base.weight.data, bits, vq_dim, group_size, seed)
        self.weight = nn.Parameter(w_fq.to(base.weight.dtype), requires_grad=False)
        # Keep the original FP base on CPU only for merge_requant export. Store as a
        # plain attribute (NOT a registered buffer) so nn.Module.to()/.cuda() never
        # moves this 28GB tensor to GPU (which would OOM alongside the frozen base).
        self._orig_weight = base.weight.data.detach().to("cpu").clone()
        if base.bias is not None:
            self.bias = nn.Parameter(base.bias.data.clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self.lora_rank = int(lora_rank)
        self.lora_scaling = lora_alpha / max(lora_rank, 1)
        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.lora_rank, self.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.lora_rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # weight is already the frozen rot+VQ dequantized base (no per-step recompute).
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x, self.weight.to(x.dtype), bias)
        lora = self.lora_dropout(x)
        lora = F.linear(lora, self.lora_A.to(x.dtype))
        lora = F.linear(lora, self.lora_B.to(x.dtype))
        return out + lora * self.lora_scaling

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """original FP base + LoRA delta (re-quantized by make_wsq_rot_vq downstream)."""
        delta = (self.lora_B @ self.lora_A) * self.lora_scaling
        return self._orig_weight.to(delta.device) + delta.to(self._orig_weight.dtype)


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


def replace_linears_with_rotvq_qat(
    model,
    bits: int,
    vq_dim: int,
    cfg,
    group_size: int = 128,
    seed: int = 0,
    iters: int = 12,
    precomputed_weights: Optional[dict] = None,
) -> int:
    """Replace all target Linear modules with :class:`RotVQFakeQuantLinear`.

    All 40 layers x 7 Linear get a rot+VQ fake-quant base at ``bits`` (no plan);
    the frozen base is precomputed once. Returns number of modules replaced.
    Keeps ``_orig_weight`` on CPU and only moves the trainable/forward tensors
    to the module device (avoids paying 28GB twice on GPU).

    If ``precomputed_weights`` is provided (dict of layer_idx.name -> tensor),
    the k-means computation is skipped and the cached dequantized weights are
    used directly.  ``iters`` controls k-means iterations (ignored when
    precomputed_weights is given).
    """
    decoder_layers = _get_decoder_layers(model)
    n_replaced = 0
    for layer_idx, layer in enumerate(decoder_layers):
        targets = [
            name
            for name, module in layer.named_modules()
            if isinstance(module, nn.Linear) and any(k in name for k in _LINEAR_KEYS)
        ]
        for name in targets:
            module = layer.get_submodule(name)
            dev = module.weight.device
            precomp_w = None
            if precomputed_weights is not None:
                key = f"{layer_idx}.{name}"
                precomp_w = precomputed_weights.get(key)
                if precomp_w is not None:
                    precomp_w = precomp_w.to(dev)
            if precomp_w is not None:
                new_module = RotVQFakeQuantLinear(
                    module,
                    bits=bits,
                    vq_dim=vq_dim,
                    group_size=group_size,
                    seed=seed,
                    lora_rank=cfg.lora_rank,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                    precomputed_weight=precomp_w,
                )
            else:
                w_fq = rot_vq_dequantize(
                    module.weight.data, bits, vq_dim, group_size, seed, iters=iters,
                )
                new_module = RotVQFakeQuantLinear(
                    module,
                    bits=bits,
                    vq_dim=vq_dim,
                    group_size=group_size,
                    seed=seed,
                    lora_rank=cfg.lora_rank,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                    precomputed_weight=w_fq,
                )
            # Move only forward/trainable tensors to device; keep _orig_weight on CPU.
            new_module.weight.data = new_module.weight.data.to(dev)
            new_module.lora_A.data = new_module.lora_A.data.to(dev)
            new_module.lora_B.data = new_module.lora_B.data.to(dev)
            if new_module.bias is not None:
                new_module.bias.data = new_module.bias.data.to(dev)
            replace_module(layer, name, new_module)
            n_replaced += 1
        if (layer_idx + 1) % 8 == 0 or layer_idx == len(decoder_layers) - 1:
            logger.info(
                "replace_linears_with_rotvq_qat: layer %d/%d (%d modules)",
                layer_idx + 1, len(decoder_layers), n_replaced,
            )
    logger.info(
        "replace_linears_with_rotvq_qat: replaced %d Linear modules (bits=%d, vq_dim=%d, seed=%d)",
        n_replaced, bits, vq_dim, seed,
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


# ── RotVQ weight caching (avoid recomputing k-means) ─────────────────

def save_rotvq_weights(model, path: str) -> int:
    """Save dequantized weights from all RotVQFakeQuantLinear modules.

    Returns the number of modules saved.  The saved dict maps
    ``"{layer_idx}.{name}"`` -> CPU float16 tensor.
    """
    import torch
    weights = {}
    decoder_layers = _get_decoder_layers(model)
    for layer_idx, layer in enumerate(decoder_layers):
        for name, module in layer.named_modules():
            if isinstance(module, RotVQFakeQuantLinear):
                key = f"{layer_idx}.{name}"
                weights[key] = module.weight.data.detach().to("cpu").clone()
    torch.save(weights, path)
    logger.info("save_rotvq_weights: saved %d modules to %s", len(weights), path)
    return len(weights)


def load_rotvq_weights(path: str) -> dict:
    """Load precomputed dequantized weights from file."""
    import torch
    weights = torch.load(path, map_location="cpu", weights_only=True)
    logger.info("load_rotvq_weights: loaded %d modules from %s", len(weights), path)
    return weights
