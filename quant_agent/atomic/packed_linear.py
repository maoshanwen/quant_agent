from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import AtomicOps, QuantizedWeight

MANIFEST_FILENAME = "atomic_packed_manifest.json"
WEIGHTS_FILENAME = "atomic_packed_weights.pt"


class PackedWeightChunk(nn.Module):
    """单个输出行分块的 packed 权重."""

    def __init__(
        self,
        *,
        row_start: int,
        row_end: int,
        qweight: QuantizedWeight,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.row_start = row_start
        self.row_end = row_end
        self.group_size = qweight.group_size
        self.original_shape = tuple(qweight.original_shape)
        self.metadata = dict(qweight.metadata)

        self.register_buffer("data", qweight.data.detach().cpu())
        self.register_buffer("scales", qweight.scales.detach().cpu())
        zeros = qweight.zeros.detach().cpu() if qweight.zeros is not None else torch.empty(0)
        bits_map = qweight.bits_map.detach().cpu() if qweight.bits_map is not None else torch.empty(0, dtype=torch.long)
        self.register_buffer("zeros", zeros)
        self.register_buffer("bits_map", bits_map)
        if bias is None:
            self.register_buffer("bias", torch.empty(0))
        else:
            self.register_buffer("bias", bias.detach().cpu())

    def to_quantized_weight(self, awq_scale: Optional[torch.Tensor] = None) -> QuantizedWeight:
        zeros = self.zeros if self.zeros.numel() else None
        bits_map = self.bits_map if self.bits_map.numel() else None
        meta = dict(self.metadata)
        if awq_scale is not None and awq_scale.numel():
            meta['awq_scale'] = awq_scale
        return QuantizedWeight(
            data=self.data,
            scales=self.scales,
            zeros=zeros,
            bits_map=bits_map,
            group_size=self.group_size,
            original_shape=self.original_shape,
            metadata=meta,
        )

    def export_state(self) -> dict:
        return {
            "row_start": self.row_start,
            "row_end": self.row_end,
            "group_size": self.group_size,
            "original_shape": self.original_shape,
            "metadata": self.metadata,
            "data": self.data.detach().cpu(),
            "scales": self.scales.detach().cpu(),
            "zeros": self.zeros.detach().cpu(),
            "bits_map": self.bits_map.detach().cpu(),
            "bias": self.bias.detach().cpu(),
        }

    @classmethod
    def from_state(cls, state: dict, awq_scale: Optional[torch.Tensor] = None) -> "PackedWeightChunk":
        meta = dict(state["metadata"])
        if awq_scale is not None and isinstance(awq_scale, torch.Tensor) and awq_scale.numel():
            meta['awq_scale'] = awq_scale
        legacy_awq = state.get("awq_scale")
        if awq_scale is None and legacy_awq is not None and isinstance(legacy_awq, torch.Tensor) and legacy_awq.numel():
            meta['awq_scale'] = legacy_awq
        qweight = QuantizedWeight(
            data=state["data"],
            scales=state["scales"],
            zeros=state["zeros"] if state["zeros"].numel() else None,
            bits_map=state["bits_map"] if state["bits_map"].numel() else None,
            group_size=state["group_size"],
            original_shape=tuple(state["original_shape"]),
            metadata=meta,
        )
        bias = state["bias"] if state["bias"].numel() else None
        return cls(
            row_start=state["row_start"],
            row_end=state["row_end"],
            qweight=qweight,
            bias=bias,
        )


class PackedLinearAdapter(nn.Module):
    """保存 packed 权重并在 forward 中做 fake kernel 反量化 matmul."""

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        chunks: list[PackedWeightChunk],
        awq_scale: Optional[torch.Tensor] = None,
        runtime: str = "fake_dequant_linear",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.runtime = runtime
        self.chunks = nn.ModuleList(chunks)
        if awq_scale is not None and isinstance(awq_scale, torch.Tensor) and awq_scale.numel():
            self.register_buffer("awq_scale", awq_scale.detach().cpu())
        else:
            self.register_buffer("awq_scale", torch.empty(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        awq_s = self.awq_scale if self.awq_scale.numel() else None
        outputs = []
        for chunk in self.chunks:
            qweight = chunk.to_quantized_weight(awq_scale=awq_s)
            weight = AtomicOps.dequantize(qweight).to(device=x.device, dtype=x.dtype)
            bias = chunk.bias.to(device=x.device, dtype=x.dtype) if chunk.bias.numel() else None
            outputs.append(F.linear(x, weight, bias))
        return torch.cat(outputs, dim=-1) if len(outputs) > 1 else outputs[0]

    def export_state(self) -> dict:
        state = {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "runtime": self.runtime,
            "chunks": [chunk.export_state() for chunk in self.chunks],
        }
        if self.awq_scale.numel():
            state["awq_scale"] = self.awq_scale.detach().cpu()
        return state

    @classmethod
    def from_state(cls, state: dict) -> "PackedLinearAdapter":
        awq_scale = state.get("awq_scale")
        chunks = [PackedWeightChunk.from_state(cs, awq_scale=awq_scale) for cs in state["chunks"]]
        return cls(
            in_features=state["in_features"],
            out_features=state["out_features"],
            chunks=chunks,
            awq_scale=awq_scale,
            runtime=state.get("runtime", "fake_dequant_linear"),
        )


def replace_module(root: nn.Module, module_name: str, new_module: nn.Module) -> None:
    parent = root
    parts = module_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def collect_packed_adapters(model: nn.Module) -> dict[str, dict]:
    packed = {}
    for name, module in model.named_modules():
        if isinstance(module, PackedLinearAdapter):
            packed[name] = module.export_state()
    return packed


def save_packed_adapters(
    model: nn.Module,
    output_dir: str,
    *,
    base_model_path: str,
    plan_id: str,
    kv_runtime: Optional[dict] = None,
) -> None:
    output_path = Path(output_dir)
    packed = collect_packed_adapters(model)
    torch.save(packed, output_path / WEIGHTS_FILENAME)
    manifest = {
        "format": "atomic_packed_v1",
        "runtime": "fake_dequant_linear",
        "base_model_path": base_model_path,
        "plan_id": plan_id,
        "weights_file": WEIGHTS_FILENAME,
        "modules": sorted(packed.keys()),
        "kv_runtime": kv_runtime or {},
    }
    with open(output_path / MANIFEST_FILENAME, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_packed_adapters(model: nn.Module, output_dir: str) -> nn.Module:
    output_path = Path(output_dir)
    packed = torch.load(output_path / WEIGHTS_FILENAME, map_location="cpu", weights_only=True)
    for module_name, state in packed.items():
        replace_module(model, module_name, PackedLinearAdapter.from_state(state))
    return model


def is_packed_atomic_dir(model_path: str) -> bool:
    return (Path(model_path) / MANIFEST_FILENAME).exists()


def read_packed_manifest(model_path: str) -> dict:
    with open(Path(model_path) / MANIFEST_FILENAME, encoding="utf-8") as f:
        return json.load(f)