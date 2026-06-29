"""单样本生命流程全追踪 — KV cache + 激活 + 参数扰动.

跟踪一个校准样本在模型每一层的完整生命流程:
1. FP 模型前向: 记录每层的输出激活、K 投影、V 投影
2. 量化模型前向: 相同样本, 记录相同信号
3. 逐层比对: MSE, cosine similarity, KV 漂移, 参数扰动
4. 输出 LifecycleTrace: 包含 error_curve, kv_drift_curve, param_perturb_curve
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_LINEAR_KEYS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _extract_layer_idx(name: str) -> int:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                continue
    return -1


@dataclass
class LayerSnapshot:
    """单层追踪快照 — FP 和量化模型的输出比对."""

    layer_idx: int
    activation_mse: float = 0.0
    activation_cosine: float = 1.0
    kv_key_mse: float = 0.0
    kv_value_mse: float = 0.0
    kv_cosine: float = 1.0
    param_perturbation: float = 0.0
    param_max_delta: float = 0.0
    # per-neuron 信号
    per_neuron_weight_mse: Optional[dict[str, list[float]]] = None
    per_dim_activation_mse: Optional[list[float]] = None
    error_amplification: float = 1.0

    _fp_activation: Optional[torch.Tensor] = field(default=None, repr=False)
    _fp_key_state: Optional[torch.Tensor] = field(default=None, repr=False)
    _fp_value_state: Optional[torch.Tensor] = field(default=None, repr=False)

    def clear_raw_tensors(self) -> None:
        self._fp_activation = None
        self._fp_key_state = None
        self._fp_value_state = None


@dataclass
class LifecycleTrace:
    """完整生命追踪结果."""

    sample_text: str = ""
    snapshots: list[LayerSnapshot] = field(default_factory=list)
    error_curve: list[float] = field(default_factory=list)
    kv_drift_curve: list[float] = field(default_factory=list)
    param_perturb_curve: list[float] = field(default_factory=list)
    amplification_curve: list[float] = field(default_factory=list)


class LifecycleTracer:
    """单样本生命流程追踪器.

    支持 context manager 自动清理 hooks:
        with LifecycleTracer() as tracer:
            fp_snaps = tracer.trace_fp(model, sample)
            trace = tracer.trace_quant(model, sample, fp_snapshots=fp_snaps)
    """

    def __init__(self, interval: int = 1) -> None:
        self._injected_weight_errors: dict[int, dict[str, list[float]]] = {}
        self._captured_act_scales: dict[int, dict[str, "torch.Tensor"]] = {}
        self._hooks: list = []
        self._interval = interval

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()
        return False

    def remove_hooks(self) -> None:
        """清理所有注册的 forward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def inject_neuron_weight_errors(
        self,
        layer_idx: int,
        errors: dict[str, list[float]],
    ) -> None:
        """量化阶段调用: 注入 per-neuron 权重误差, trace_quant 时会带入 snapshot."""
        if errors:
            self._injected_weight_errors[layer_idx] = errors

    def clear_injected_weight_errors(self) -> None:
        """清理量化阶段注入的 per-neuron 误差缓存."""
        self._injected_weight_errors.clear()

    def get_act_scales(
        self,
        layer_idx: int,
        module_key: str,
    ) -> Optional["torch.Tensor"]:
        """获取 FP trace 中捕获的 per-channel 激活统计."""
        return self._captured_act_scales.get(layer_idx, {}).get(module_key)

    def trace_fp(
        self,
        model,
        sample_input: dict,
        device: str = "cpu",
    ) -> list[LayerSnapshot]:
        """FP 模型前向 — 记录每层输出激活和 KV 状态."""
        import torch
        import torch.nn as nn

        snapshots: dict[int, LayerSnapshot] = {}
        hooks = []

        def _make_layer_hook(layer_idx: int):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                if layer_idx not in snapshots:
                    snapshots[layer_idx] = LayerSnapshot(layer_idx=layer_idx)
                snapshots[layer_idx]._fp_activation = out.detach().cpu().clone()
            return hook_fn

        def _make_kv_hook(layer_idx: int, is_key: bool):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                if layer_idx not in snapshots:
                    snapshots[layer_idx] = LayerSnapshot(layer_idx=layer_idx)
                if is_key:
                    snapshots[layer_idx]._fp_key_state = out.detach().cpu().clone()
                else:
                    snapshots[layer_idx]._fp_value_state = out.detach().cpu().clone()
            return hook_fn

        def _make_act_scale_hook(layer_idx: int, module_key: str):
            captured = self._captured_act_scales
            def hook_fn(module, input, output):
                inp = input[0] if isinstance(input, tuple) else input
                act_s = inp.detach().abs().amax(dim=tuple(range(inp.dim() - 1)))
                captured.setdefault(layer_idx, {})[module_key] = act_s.cpu()
            return hook_fn

        decoder_layers = self._get_decoder_layers(model)
        for idx, layer in enumerate(decoder_layers):
            hooks.append(layer.register_forward_hook(_make_layer_hook(idx)))
            for name, module in layer.named_modules():
                if isinstance(module, nn.Linear):
                    if "k_proj" in name:
                        hooks.append(module.register_forward_hook(
                            _make_kv_hook(idx, is_key=True)
                        ))
                    elif "v_proj" in name:
                        hooks.append(module.register_forward_hook(
                            _make_kv_hook(idx, is_key=False)
                        ))
                    module_key = name.split(".")[-1] if "." in name else name
                    if any(k in name for k in _LINEAR_KEYS):
                        hooks.append(module.register_forward_hook(
                            _make_act_scale_hook(idx, module_key)
                        ))

        model.eval()
        with torch.no_grad():
            inputs = {k: v.to(device) for k, v in sample_input.items()
                      if isinstance(v, torch.Tensor)}
            model(**inputs)

        for h in hooks:
            h.remove()

        n_act = sum(len(v) for v in self._captured_act_scales.values())
        result = [snapshots[i] for i in sorted(snapshots.keys())]
        logger.info(f"FP trace: {len(result)} layers captured, {n_act} act_scales captured")
        return result

    def trace_quant(
        self,
        model,
        sample_input: dict,
        device: str = "cpu",
        fp_snapshots: list[LayerSnapshot] = None,
    ) -> LifecycleTrace:
        """量化模型前向 — 与 FP 快照比对, 计算逐层误差 + per-neuron 分解."""
        import torch
        import torch.nn as nn

        fp_by_layer = {s.layer_idx: s for s in (fp_snapshots or [])}
        quant_activations: dict[int, torch.Tensor] = {}
        quant_inputs: dict[int, torch.Tensor] = {}
        quant_keys: dict[int, torch.Tensor] = {}
        quant_values: dict[int, torch.Tensor] = {}
        hooks = []

        def _make_layer_hook(layer_idx: int):
            def hook_fn(module, input, output):
                inp = input[0] if isinstance(input, tuple) else input
                out = output[0] if isinstance(output, tuple) else output
                quant_inputs[layer_idx] = inp.detach().cpu().clone()
                quant_activations[layer_idx] = out.detach().cpu().clone()
            return hook_fn

        def _make_kv_hook(layer_idx: int, is_key: bool):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                target = quant_keys if is_key else quant_values
                target[layer_idx] = out.detach().cpu().clone()
            return hook_fn

        decoder_layers = self._get_decoder_layers(model)
        for idx, layer in enumerate(decoder_layers):
            hooks.append(layer.register_forward_hook(_make_layer_hook(idx)))
            for name, module in layer.named_modules():
                if isinstance(module, nn.Linear):
                    if "k_proj" in name:
                        hooks.append(module.register_forward_hook(
                            _make_kv_hook(idx, is_key=True)
                        ))
                    elif "v_proj" in name:
                        hooks.append(module.register_forward_hook(
                            _make_kv_hook(idx, is_key=False)
                        ))

        # FP 输入也需要 hook (用于计算误差放大)
        fp_inputs: dict[int, torch.Tensor] = {}
        fp_hooks = []

        def _make_fp_input_hook(layer_idx: int):
            def hook_fn(module, input, output):
                inp = input[0] if isinstance(input, tuple) else input
                fp_inputs[layer_idx] = inp.detach().cpu().clone()
            return hook_fn

        # 先跑一次 FP 模型收集输入 (如果 fp_snapshots 存在说明 FP 模型还在)
        # 注意: FP 模型可能已被量化覆盖, 所以这里直接用量化模型的输入
        # 误差放大 = output_error / input_error, 两者都基于量化模型 vs FP 的差异

        model.eval()
        with torch.no_grad():
            inputs = {k: v.to(device) for k, v in sample_input.items()
                      if isinstance(v, torch.Tensor)}
            model(**inputs)

        for h in hooks:
            h.remove()

        snapshots = []
        prev_output_error_norm = 0.0

        for fp_snap in (fp_snapshots or []):
            idx = fp_snap.layer_idx
            snap = LayerSnapshot(layer_idx=idx)

            # 携带已注入的 per-neuron 权重误差
            injected = self._injected_weight_errors.get(idx)
            if injected is not None:
                snap.per_neuron_weight_mse = injected

            if idx in quant_activations and fp_snap._fp_activation is not None:
                fp_act = fp_snap._fp_activation.float()
                q_act = quant_activations[idx].float()

                # 标量 MSE + cosine (兼容)
                snap.activation_mse, snap.activation_cosine = self._compare_tensors(
                    fp_snap._fp_activation, quant_activations[idx],
                )

                # per-dim activation MSE: 对 batch 和 seq 维度求均值
                if fp_act.shape == q_act.shape and fp_act.dim() == 3:
                    per_dim = ((fp_act - q_act) ** 2).mean(dim=[0, 1])
                    snap.per_dim_activation_mse = per_dim.tolist()

                # 误差放大: output_error_norm / input_error_norm
                output_error_norm = (fp_act - q_act).norm().item()
                if idx in quant_inputs and idx in fp_by_layer:
                    fp_inp = fp_by_layer[idx]._fp_activation  # 上一层的 FP 输出 = 本层 FP 输入
                    # 第一层: 输入误差 = 0 (embedding 未量化), 用上一轮输出误差代替
                    if idx == 0:
                        snap.error_amplification = 0.0
                    elif prev_output_error_norm > 1e-10:
                        snap.error_amplification = output_error_norm / prev_output_error_norm
                    else:
                        snap.error_amplification = 0.0
                prev_output_error_norm = output_error_norm

            if idx in quant_keys and fp_snap._fp_key_state is not None:
                snap.kv_key_mse, _ = self._compare_tensors(
                    fp_snap._fp_key_state, quant_keys[idx],
                )

            if idx in quant_values and fp_snap._fp_value_state is not None:
                snap.kv_value_mse, _ = self._compare_tensors(
                    fp_snap._fp_value_state, quant_values[idx],
                )

            if snap.kv_key_mse > 0 or snap.kv_value_mse > 0:
                fp_kv = []
                q_kv = []
                if fp_snap._fp_key_state is not None and idx in quant_keys:
                    fp_kv.append(fp_snap._fp_key_state)
                    q_kv.append(quant_keys[idx])
                if fp_snap._fp_value_state is not None and idx in quant_values:
                    fp_kv.append(fp_snap._fp_value_state)
                    q_kv.append(quant_values[idx])
                if fp_kv:
                    import torch
                    fp_cat = torch.cat([t.flatten() for t in fp_kv])
                    q_cat = torch.cat([t.flatten() for t in q_kv])
                    snap.kv_cosine = torch.nn.functional.cosine_similarity(
                        fp_cat.unsqueeze(0), q_cat.unsqueeze(0),
                    ).item()

            snapshots.append(snap)

        trace = LifecycleTrace(
            snapshots=snapshots,
            error_curve=[s.activation_mse for s in snapshots],
            kv_drift_curve=[
                (s.kv_key_mse + s.kv_value_mse) / 2.0 for s in snapshots
            ],
            param_perturb_curve=[s.param_perturbation for s in snapshots],
            amplification_curve=[s.error_amplification for s in snapshots],
        )

        for fp_snap in (fp_snapshots or []):
            fp_snap.clear_raw_tensors()

        self.clear_injected_weight_errors()

        logger.info(
            f"Quant trace: {len(snapshots)} layers, "
            f"mean_act_mse={sum(trace.error_curve) / max(len(trace.error_curve), 1):.6f}, "
            f"mean_kv_drift={sum(trace.kv_drift_curve) / max(len(trace.kv_drift_curve), 1):.6f}"
        )
        return trace

    def compare_weights(
        self,
        fp_state_dict: dict[str, torch.Tensor],
        quant_state_dict: dict[str, torch.Tensor],
        num_layers: int,
    ) -> list[float]:
        """逐层参数扰动: ||w_quant - w_fp||_2 / ||w_fp||_2."""
        import torch

        layer_perturbations: dict[int, list[float]] = {}

        for name, fp_w in fp_state_dict.items():
            if not any(k in name for k in _LINEAR_KEYS):
                continue
            idx = _extract_layer_idx(name)
            if idx < 0:
                continue
            if name not in quant_state_dict:
                continue

            q_w = quant_state_dict[name]
            fp_f = fp_w.detach().float()
            q_f = q_w.detach().float()

            if fp_f.shape != q_f.shape:
                continue

            fp_norm = fp_f.norm().item()
            if fp_norm < 1e-8:
                continue

            perturb = (q_f - fp_f).norm().item() / fp_norm
            layer_perturbations.setdefault(idx, []).append(perturb)

        result = []
        for i in range(num_layers):
            if i in layer_perturbations:
                result.append(
                    sum(layer_perturbations[i]) / len(layer_perturbations[i])
                )
            else:
                result.append(0.0)

        return result

    @staticmethod
    def _compare_tensors(
        fp_tensor: torch.Tensor,
        quant_tensor: torch.Tensor,
    ) -> tuple[float, float]:
        """比较两个 tensor 的 MSE 和 cosine similarity."""
        import torch

        fp = fp_tensor.float()
        q = quant_tensor.float()

        if fp.shape != q.shape:
            min_len = min(fp.shape[-1], q.shape[-1])
            fp = fp[..., :min_len]
            q = q[..., :min_len]

        mse = ((fp - q) ** 2).mean().item()
        cosine = torch.nn.functional.cosine_similarity(
            fp.flatten().unsqueeze(0),
            q.flatten().unsqueeze(0),
        ).item()

        return mse, cosine

    @staticmethod
    def _get_decoder_layers(model) -> list:
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return list(model.model.layers)
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            return list(model.transformer.h)
        raise ValueError("Cannot find decoder layers in model architecture")
