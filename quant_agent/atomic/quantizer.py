"""AtomicQuantizer — 原子量化执行引擎.

全新量化管道, 拥有完整的模型加载 → 原子量化 → 生命追踪流程:
1. 加载模型到 CPU (FP16)
2. 选取校准样本, FP 前向追踪 (激活 + KV 状态)
3. 逐层原子量化 (per-neuron/channel 精度控制)
4. 量化后前向追踪, 与 FP 基线对比
5. 计算参数扰动, 输出 LifecycleTrace
"""

from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from ..config.schema import AtomicQuantConfig
from ..core.types import AtomicLayerPlan, AtomicQuantPlan
from ..profiler.lifecycle_tracer import LifecycleTracer, LifecycleTrace
from .primitives import AtomicPrimitives
from .ops import AtomicOps

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_LINEAR_KEYS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class AtomicQuantizer:
    """原子量化执行引擎."""

    def __init__(self, config: AtomicQuantConfig) -> None:
        self.config = config
        self.tracer = LifecycleTracer()

    def quantize(
        self,
        model_path: str,
        plan: AtomicQuantPlan,
        calib_data_dir: str,
    ) -> tuple[str, LifecycleTrace]:
        """执行原子量化 + 生命追踪.

        Returns: (output_dir, LifecycleTrace)
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        output_dir = str(
            Path(model_path).parent
            / f"{Path(model_path).name}_atomic_{plan.plan_id}"
        )
        os.makedirs(output_dir, exist_ok=True)

        logger.info(f"AtomicQuantizer: loading model from {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="cpu",
            trust_remote_code=True,
        )
        model.eval()

        device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        sample_input = self._pick_calib_sample(tokenizer, calib_data_dir)
        sample_text = tokenizer.decode(
            sample_input["input_ids"][0][:50],
            skip_special_tokens=True,
        ) if sample_input else ""

        # ---- Phase 1: FP 追踪 ----
        logger.info("Phase 1: FP tracing pass")
        fp_state_dict = {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if any(k in name for k in _LINEAR_KEYS)
        }

        fp_snapshots = []
        if sample_input:
            model_on_device = model.to(device) if device != "cpu" else model
            fp_snapshots = self.tracer.trace_fp(model_on_device, sample_input, device)
            if device != "cpu":
                model.cpu()
                if device == "cuda":
                    torch.cuda.empty_cache()

        # ---- Phase 2: 逐层原子量化 ----
        logger.info("Phase 2: atomic quantization")
        decoder_layers = self._get_decoder_layers(model)
        num_layers = len(decoder_layers)
        plan_by_layer = {l.layer_idx: l for l in plan.layers}

        for layer_idx in range(num_layers):
            layer = decoder_layers[layer_idx]
            layer_plan = plan_by_layer.get(layer_idx)

            if layer_plan is None:
                layer_plan = AtomicLayerPlan(
                    layer_idx=layer_idx,
                    base_bits=self.config.initial_bits,
                    method="uniform",
                )

            if layer_plan.base_bits >= 16 and layer_plan.method == "uniform":
                logger.debug(f"Layer {layer_idx}: skip (FP16)")
                continue

            layer.to(device)
            layer_errors = self._quantize_layer_modules(layer, layer_plan, device)
            if layer_errors:
                self.tracer.inject_neuron_weight_errors(layer_idx, layer_errors)
            layer.to("cpu")

            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            logger.debug(
                f"Layer {layer_idx}/{num_layers}: "
                f"{layer_plan.method} base={layer_plan.base_bits}bit"
            )

        # ---- Phase 3: 量化后追踪 ----
        logger.info("Phase 3: quantized tracing pass")
        trace = LifecycleTrace(sample_text=sample_text)

        if sample_input and fp_snapshots:
            model_on_device = model.to(device) if device != "cpu" else model
            trace = self.tracer.trace_quant(
                model_on_device, sample_input, device, fp_snapshots,
            )
            trace.sample_text = sample_text
            if device != "cpu":
                model.cpu()
                if device == "cuda":
                    torch.cuda.empty_cache()

        # ---- Phase 4: 参数扰动 ----
        quant_state_dict = {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters()
            if any(k in name for k in _LINEAR_KEYS)
        }

        param_perturb = self.tracer.compare_weights(
            fp_state_dict, quant_state_dict, num_layers,
        )
        trace.param_perturb_curve = param_perturb

        for snap in trace.snapshots:
            if snap.layer_idx < len(param_perturb):
                snap.param_perturbation = param_perturb[snap.layer_idx]

        del fp_state_dict, quant_state_dict
        gc.collect()

        # ---- Phase 5: 保存 ----
        logger.info(f"Saving quantized model to {output_dir}")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        self._save_trace_metadata(output_dir, trace, plan)

        logger.info(
            f"AtomicQuantizer done: {output_dir}, "
            f"mean_act_error={sum(trace.error_curve) / max(len(trace.error_curve), 1):.6f}, "
            f"mean_param_perturb={sum(trace.param_perturb_curve) / max(len(trace.param_perturb_curve), 1):.6f}"
        )

        return output_dir, trace

    def _quantize_layer_modules(
        self,
        layer,
        layer_plan: AtomicLayerPlan,
        device: str,
    ) -> dict[str, list[float]]:
        """对单层内的所有 Linear 模块执行原子量化.

        Returns: {module_name: per_neuron_mse} for each quantized Linear.
        """
        import torch
        import torch.nn as nn

        per_neuron_errors: dict[str, list[float]] = {}

        for name, module in layer.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not any(k in name for k in _LINEAR_KEYS):
                continue

            w = module.weight.data.to(device).float()

            if layer_plan.smooth_mask is not None:
                w = self._apply_selective_smooth(w, layer_plan)

            if layer_plan.method == "uniform":
                qw = AtomicOps.quantize_uniform(
                    w, bits=layer_plan.base_bits, group_size=128,
                )
            elif layer_plan.method == "outlier_split":
                outlier_map = AtomicPrimitives.detect_outliers(
                    w, threshold_sigma=self.config.outlier_threshold_sigma,
                )
                qw = AtomicOps.quantize_with_outlier_split(
                    w, outlier_map.mask,
                    base_bits=layer_plan.base_bits,
                    outlier_bits=layer_plan.high_bits,
                )
            elif layer_plan.method == "neuron_mixed":
                importance = AtomicPrimitives.compute_neuron_importance(w)
                outlier_map = AtomicPrimitives.detect_outliers(
                    w, threshold_sigma=self.config.outlier_threshold_sigma,
                )
                comp = AtomicPrimitives.identify_compensation_neurons(
                    importance, outlier_map,
                    protect_ratio=self.config.protect_ratio,
                )

                bits_map = torch.full(
                    (w.shape[0],), layer_plan.base_bits, dtype=torch.long,
                )
                for idx in comp.high_bits_indices:
                    bits_map[idx] = layer_plan.high_bits
                for idx in comp.outlier_indices:
                    if bits_map[idx] < layer_plan.high_bits:
                        bits_map[idx] = layer_plan.high_bits

                if layer_plan.protect_mask:
                    for idx in layer_plan.protect_mask:
                        if idx < bits_map.shape[0]:
                            bits_map[idx] = layer_plan.high_bits

                qw = AtomicOps.quantize_neuron_mixed(w, bits_map)
            else:
                qw = AtomicOps.quantize_uniform(w, bits=layer_plan.base_bits)

            w_deq = AtomicOps.dequantize(qw).to(device).float()

            # per-neuron 权重误差: 每个输出神经元的 MSE
            neuron_mse = ((w - w_deq) ** 2).mean(dim=1).tolist()
            module_key = name.split(".")[-1] if "." in name else name
            per_neuron_errors[module_key] = neuron_mse

            module.weight.data = w_deq.to(module.weight.dtype).to(module.weight.device)

        return per_neuron_errors

    def _apply_selective_smooth(
        self,
        weight: torch.Tensor,
        layer_plan: AtomicLayerPlan,
    ) -> torch.Tensor:
        """对指定神经元做 selective smooth."""
        import torch

        if not layer_plan.smooth_mask:
            return weight

        mask = torch.zeros(weight.shape[1], dtype=torch.bool)
        for idx in layer_plan.smooth_mask:
            if idx < mask.shape[0]:
                mask[idx] = True

        act_scales = weight.abs().mean(dim=0)

        return AtomicPrimitives.selective_smooth(
            weight, act_scales,
            alpha=self.config.smooth_alpha,
            target_mask=mask,
        )

    def _pick_calib_sample(
        self,
        tokenizer,
        calib_data_dir: str,
    ) -> Optional[dict]:
        """从校准数据中选取一个样本."""
        if not calib_data_dir:
            return None

        calib_path = Path(calib_data_dir)
        if not calib_path.exists():
            return None

        for jsonl in calib_path.glob("*.jsonl"):
            with open(jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text", "")
                    if text:
                        return tokenizer(
                            text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=2048,
                        )
        return None

    @staticmethod
    def _get_decoder_layers(model) -> list:
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return list(model.model.layers)
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            return list(model.transformer.h)
        raise ValueError("Cannot find decoder layers in model architecture")

    @staticmethod
    def _save_trace_metadata(
        output_dir: str,
        trace: LifecycleTrace,
        plan: AtomicQuantPlan,
    ) -> None:
        """保存追踪元数据到 JSON."""
        metadata = {
            "plan_id": plan.plan_id,
            "source": plan.source,
            "num_layers": len(trace.snapshots),
            "sample_text_preview": trace.sample_text[:100],
            "error_curve": trace.error_curve,
            "kv_drift_curve": trace.kv_drift_curve,
            "param_perturb_curve": trace.param_perturb_curve,
            "amplification_curve": trace.amplification_curve,
            "snapshots": [
                {
                    "layer_idx": s.layer_idx,
                    "activation_mse": s.activation_mse,
                    "activation_cosine": s.activation_cosine,
                    "kv_key_mse": s.kv_key_mse,
                    "kv_value_mse": s.kv_value_mse,
                    "kv_cosine": s.kv_cosine,
                    "param_perturbation": s.param_perturbation,
                    "error_amplification": s.error_amplification,
                    "per_dim_activation_mse": s.per_dim_activation_mse,
                    "per_neuron_weight_mse": s.per_neuron_weight_mse,
                }
                for s in trace.snapshots
            ],
        }
        meta_path = Path(output_dir) / "atomic_trace.json"
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
