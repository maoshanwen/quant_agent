from __future__ import annotations

from dataclasses import dataclass
from types import MethodType
from typing import Optional

import torch
from transformers.cache_utils import Cache


@dataclass
class KVLayerRuntimeConfig:
    kv_bits: int = 16
    kv_granularity: str = "per_head"


class QuantizedKVTensor:
    def __init__(
        self,
        *,
        data: torch.Tensor,
        scale: torch.Tensor,
        bits: int,
        granularity: str,
        dtype: torch.dtype,
        device: torch.device,
        shape: tuple[int, ...],
    ) -> None:
        self.data = data
        self.scale = scale
        self.bits = bits
        self.granularity = granularity
        self.dtype = dtype
        self.device = device
        self.shape = shape

    @classmethod
    def from_tensor(
        cls,
        tensor: torch.Tensor,
        *,
        bits: int,
        granularity: str,
    ) -> "QuantizedKVTensor":
        if bits >= 16:
            scale = torch.ones(1, dtype=torch.float32, device=tensor.device)
            return cls(
                data=tensor.detach().clone(),
                scale=scale,
                bits=bits,
                granularity="fp",
                dtype=tensor.dtype,
                device=tensor.device,
                shape=tuple(tensor.shape),
            )

        work = tensor.detach().float()
        qmax = (1 << (bits - 1)) - 1
        qmin = -(1 << (bits - 1))

        if granularity == "per_tensor":
            reduce_dims = tuple(range(work.dim()))
        elif granularity == "per_head":
            reduce_dims = tuple(i for i in range(work.dim()) if i not in (0, 1))
        elif granularity == "per_channel":
            reduce_dims = tuple(range(work.dim() - 1))
        else:
            reduce_dims = tuple(range(work.dim()))

        scale = work.abs().amax(dim=reduce_dims, keepdim=True) / max(qmax, 1)
        scale = torch.clamp(scale, min=1e-8)
        qdata = torch.clamp(torch.round(work / scale), qmin, qmax).to(torch.int8)
        return cls(
            data=qdata,
            scale=scale.detach().clone(),
            bits=bits,
            granularity=granularity,
            dtype=tensor.dtype,
            device=tensor.device,
            shape=tuple(tensor.shape),
        )

    def dequantize(self, *, device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        if self.bits >= 16 or self.granularity == "fp":
            result = self.data
        else:
            result = self.data.float() * self.scale
        if device is not None:
            result = result.to(device)
        if dtype is not None:
            result = result.to(dtype)
        return result

    def index_select_batch(self, indices: torch.Tensor) -> None:
        self.data = self.data.index_select(0, indices.to(self.data.device))
        if self.scale.dim() > 0 and self.scale.shape[0] == self.data.shape[0]:
            self.scale = self.scale.index_select(0, indices.to(self.scale.device))
        self.shape = tuple(self.data.shape)

    def repeat_interleave_batch(self, repeats: int) -> None:
        self.data = self.data.repeat_interleave(repeats, dim=0)
        if self.scale.dim() > 0 and self.scale.shape[0] == self.shape[0]:
            self.scale = self.scale.repeat_interleave(repeats, dim=0)
        self.shape = tuple(self.data.shape)

    def crop_seq(self, max_length: int) -> None:
        seq_dim = -2
        if self.data.shape[seq_dim] > max_length:
            self.data = self.data.narrow(seq_dim, self.data.shape[seq_dim] - max_length, max_length)
            if self.scale.dim() == self.data.dim() and self.scale.shape[seq_dim] == self.shape[seq_dim]:
                self.scale = self.scale.narrow(seq_dim, self.scale.shape[seq_dim] - max_length, max_length)
            self.shape = tuple(self.data.shape)


@dataclass
class QuantizedKVEntry:
    key: QuantizedKVTensor
    value: QuantizedKVTensor


class QuantizedKVCache(Cache):
    def __init__(self, layer_configs: dict[int, KVLayerRuntimeConfig]):
        super().__init__(layers=[])
        self.layer_configs = layer_configs
        self.entries: list[Optional[QuantizedKVEntry]] = []

    def __len__(self) -> int:
        return len(self.entries)

    def _ensure_layer(self, layer_idx: int) -> None:
        while len(self.entries) <= layer_idx:
            self.entries.append(None)

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args, **kwargs):
        self._ensure_layer(layer_idx)
        config = self.layer_configs.get(layer_idx, KVLayerRuntimeConfig())
        entry = self.entries[layer_idx]

        if entry is not None:
            prev_key = entry.key.dequantize(device=key_states.device, dtype=key_states.dtype)
            prev_value = entry.value.dequantize(device=value_states.device, dtype=value_states.dtype)
            key_states = torch.cat([prev_key, key_states], dim=-2)
            value_states = torch.cat([prev_value, value_states], dim=-2)

        self.entries[layer_idx] = QuantizedKVEntry(
            key=QuantizedKVTensor.from_tensor(key_states, bits=config.kv_bits, granularity=config.kv_granularity),
            value=QuantizedKVTensor.from_tensor(value_states, bits=config.kv_bits, granularity=config.kv_granularity),
        )
        return key_states, value_states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.entries) or self.entries[layer_idx] is None:
            return 0
        return self.entries[layer_idx].key.shape[-2]

    def get_max_cache_shape(self):
        return None

    def reorder_cache(self, beam_idx: torch.LongTensor):
        for entry in self.entries:
            if entry is None:
                continue
            entry.key.index_select_batch(beam_idx)
            entry.value.index_select_batch(beam_idx)
        return self

    def batch_select_indices(self, indices: torch.Tensor):
        for entry in self.entries:
            if entry is None:
                continue
            entry.key.index_select_batch(indices)
            entry.value.index_select_batch(indices)
        return self

    def batch_repeat_interleave(self, repeats: int):
        for entry in self.entries:
            if entry is None:
                continue
            entry.key.repeat_interleave_batch(repeats)
            entry.value.repeat_interleave_batch(repeats)
        return self

    def crop(self, max_length: int):
        for entry in self.entries:
            if entry is None:
                continue
            entry.key.crop_seq(max_length)
            entry.value.crop_seq(max_length)
        return self

    def reset(self):
        self.entries = [None for _ in self.entries]

    def offload(self, layer_idx: int, only_non_sliding: bool = True):
        return None

    def prefetch(self, layer_idx: int, only_non_sliding: bool = True):
        return None


def attach_quantized_kv_cache(model, layer_configs: dict[int, KVLayerRuntimeConfig]):
    if getattr(model, "_quant_agent_kv_wrapped", False):
        return model

    original_forward = model.forward

    def wrapped_forward(self, *args, **kwargs):
        past_key_values = kwargs.get("past_key_values")
        use_cache = kwargs.get("use_cache", False)
        if use_cache and past_key_values is None:
            kwargs["past_key_values"] = QuantizedKVCache(layer_configs)
        elif isinstance(past_key_values, Cache) and not isinstance(past_key_values, QuantizedKVCache):
            kwargs["past_key_values"] = QuantizedKVCache(layer_configs)
        outputs = original_forward(*args, **kwargs)
        if hasattr(outputs, "past_key_values") and isinstance(kwargs.get("past_key_values"), QuantizedKVCache):
            try:
                outputs.past_key_values = kwargs["past_key_values"]
            except Exception:
                pass
        return outputs

    model.forward = MethodType(wrapped_forward, model)
    model._quant_agent_kv_wrapped = True
    model._quant_agent_kv_configs = layer_configs
    return model