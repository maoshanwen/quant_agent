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
import time
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from ..config.schema import AtomicQuantConfig
from ..core.types import AtomicLayerPlan, AtomicQuantPlan
from ..profiler.lifecycle_tracer import LifecycleTracer, LifecycleTrace
from .packed_linear import PackedLinearAdapter, PackedWeightChunk, replace_module, save_packed_adapters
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
        do_fp_trace = bool(sample_input) and self.config.fp_trace_enabled

        # ---- Phase 1: FP 追踪 ----
        logger.info("Phase 1: FP tracing pass")

        fp_snapshots = []
        if do_fp_trace:
            model_on_device = model.to(device) if device != "cpu" else model
            fp_snapshots = self.tracer.trace_fp(model_on_device, sample_input, device)
            if device != "cpu":
                model.cpu()
                if device == "cuda":
                    torch.cuda.empty_cache()
        elif sample_input:
            logger.info("FP tracing disabled by config (OOM-safe mode).")
            self.tracer.clear_injected_weight_errors()

        # ---- Phase 2: 逐层原子量化 ----
        logger.info("Phase 2: atomic quantization")
        decoder_layers = self._get_decoder_layers(model)
        num_layers = len(decoder_layers)
        plan_by_layer = {l.layer_idx: l for l in plan.layers}
        layer_param_perturb = [0.0 for _ in range(num_layers)]

        for layer_idx in range(num_layers):
            layer = decoder_layers[layer_idx]
            layer_plan = plan_by_layer.get(layer_idx)
            layer_start = time.perf_counter()

            if layer_plan is None:
                layer_plan = AtomicLayerPlan(
                    layer_idx=layer_idx,
                    base_bits=self.config.initial_bits,
                    method="nf4",
                )

            if layer_plan.base_bits >= 16 and layer_plan.method in ("uniform", "nf4"):
                logger.debug(f"Layer {layer_idx}: skip (FP16)")
                continue

            run_device = device
            try:
                layer.to(run_device)
                layer_errors, layer_perturb = self._quantize_layer_modules(
                    layer,
                    layer_plan,
                    run_device,
                    layer_idx=layer_idx,
                )
            except RuntimeError as e:
                is_cuda_oom = "out of memory" in str(e).lower() and run_device == "cuda"
                if not (is_cuda_oom and self.config.cpu_fallback_on_oom):
                    raise
                logger.warning(
                    f"Layer {layer_idx}: CUDA OOM during quantization, fallback to CPU for this layer."
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                layer.to("cpu")
                layer_errors, layer_perturb = self._quantize_layer_modules(
                    layer,
                    layer_plan,
                    "cpu",
                    layer_idx=layer_idx,
                )

            if layer_errors:
                self.tracer.inject_neuron_weight_errors(layer_idx, layer_errors)
            layer_param_perturb[layer_idx] = layer_perturb
            layer.to("cpu")

            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            logger.debug(
                f"Layer {layer_idx}/{num_layers}: "
                f"{layer_plan.method} base={layer_plan.base_bits}bit"
            )
            logger.info(
                "Phase 2 progress: layer %s/%s done in %.2fs, method=%s, base_bits=%s, perturb=%.6f",
                layer_idx + 1,
                num_layers,
                time.perf_counter() - layer_start,
                layer_plan.method,
                layer_plan.base_bits,
                layer_perturb,
            )

        # ---- Phase 3: 量化后追踪 ----
        logger.info("Phase 3: quantized tracing pass")
        trace = LifecycleTrace(sample_text=sample_text)

        if do_fp_trace and fp_snapshots:
            model_on_device = model.to(device) if device != "cpu" else model
            trace = self.tracer.trace_quant(
                model_on_device, sample_input, device, fp_snapshots,
            )
            trace.sample_text = sample_text
            if device != "cpu":
                model.cpu()
                if device == "cuda":
                    torch.cuda.empty_cache()
        else:
            from ..profiler.lifecycle_tracer import LayerSnapshot
            for layer_idx in range(num_layers):
                snap = LayerSnapshot(layer_idx=layer_idx)
                injected = self.tracer._injected_weight_errors.get(layer_idx)
                if injected:
                    snap.per_neuron_weight_mse = injected
                snap.param_perturbation = layer_param_perturb[layer_idx]
                trace.snapshots.append(snap)
            self.tracer.clear_injected_weight_errors()

        # ---- Phase 4: 参数扰动 (逐层统计, OOM-safe) ----
        trace.param_perturb_curve = layer_param_perturb

        for snap in trace.snapshots:
            if snap.layer_idx < len(layer_param_perturb):
                snap.param_perturbation = layer_param_perturb[snap.layer_idx]

        gc.collect()

        # ---- Phase 5: 保存 ----
        logger.info(f"Saving quantized model to {output_dir}")
        model.config.save_pretrained(output_dir)
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        save_packed_adapters(
            model,
            output_dir,
            base_model_path=model_path,
            plan_id=plan.plan_id,
            kv_runtime={
                str(layer.layer_idx): {
                    "kv_bits": layer.kv_bits,
                    "kv_granularity": layer.kv_granularity,
                }
                for layer in plan.layers
            },
        )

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
        layer_idx: Optional[int] = None,
    ) -> tuple[dict[str, list[float]], float]:
        """对单层内的所有 Linear 模块执行原子量化.

        Returns:
            - {module_name: per_neuron_mse} for each quantized Linear.
            - layer_mean_mse: 该层权重扰动均值.
        """
        import torch
        import torch.nn as nn

        per_neuron_errors: dict[str, list[float]] = {}
        layer_mse_sum = 0.0
        layer_mse_count = 0
        row_chunk_size = self.config.linear_row_chunk_size
        linear_modules = [
            (name, module)
            for name, module in layer.named_modules()
            if isinstance(module, nn.Linear) and any(k in name for k in _LINEAR_KEYS)
        ]

        for module_seq, (name, module) in enumerate(linear_modules):
            module_start = time.perf_counter()

            out_features = module.weight.data.shape[0]
            module_neuron_mse: list[float] = []
            effective_chunk = row_chunk_size if row_chunk_size and row_chunk_size > 0 else out_features
            packed_chunks: list[PackedWeightChunk] = []
            total_chunks = (out_features + effective_chunk - 1) // effective_chunk
            module_key = name.split(".")[-1] if "." in name else name

            act_s = self.tracer.get_act_scales(layer_idx, module_key) if layer_idx is not None else None
            use_awq = act_s is not None and layer_plan.base_bits <= 4 and layer_plan.method != "nf4"

            logger.info(
                "Phase 2 module start: layer=%s module=%s rows=%s cols=%s chunk=%s total_chunks=%s device=%s method=%s bits=%s awq=%s",
                layer_idx if layer_idx is not None else "?",
                name,
                out_features,
                module.weight.data.shape[1],
                effective_chunk,
                total_chunks,
                device,
                layer_plan.method,
                layer_plan.base_bits,
                use_awq,
            )

            awq_scale = None
            jump_rows: set[int] = set()
            if use_awq:
                w_full = module.weight.data.to(device).float()
                awq_scale = self._find_optimal_awq_scale(
                    w_full, act_s, layer_plan.base_bits,
                )
                if layer_plan.method == "neuron_adaptive":
                    outlier_map = AtomicPrimitives.detect_outliers(
                        w_full, threshold_sigma=self.config.outlier_threshold_sigma,
                    )
                    jump_rows = set(outlier_map.mask.nonzero(as_tuple=True)[0].tolist())
                    if jump_rows:
                        logger.info(
                            "neuron_adaptive: layer=%s module=%s jump_rows=%d/%d (%.1f%%) → gs=%d",
                            layer_idx, name, len(jump_rows), out_features,
                            len(jump_rows) / out_features * 100, layer_plan.jump_group_size,
                        )
                del w_full
            elif layer_plan.method == "neuron_adaptive":
                w_full = module.weight.data.to(device).float()
                outlier_map = AtomicPrimitives.detect_outliers(
                    w_full, threshold_sigma=self.config.outlier_threshold_sigma,
                )
                jump_rows = set(outlier_map.mask.nonzero(as_tuple=True)[0].tolist())
                if jump_rows:
                    logger.info(
                        "neuron_adaptive (no AWQ): layer=%s module=%s jump_rows=%d/%d (%.1f%%) → gs=%d",
                        layer_idx, name, len(jump_rows), out_features,
                        len(jump_rows) / out_features * 100, layer_plan.jump_group_size,
                    )

            for row_start in range(0, out_features, effective_chunk):
                row_end = min(row_start + effective_chunk, out_features)
                w = module.weight.data[row_start:row_end].to(device).float()
                w_orig = w.clone() if awq_scale is not None else w

                if layer_plan.smooth_mask is not None:
                    w = self._apply_selective_smooth(w, layer_plan)

                if awq_scale is not None:
                    w = w * awq_scale.to(device).unsqueeze(0)

                if layer_plan.method == "neuron_adaptive":
                    chunk_has_jump = any(
                        row_start <= r < row_end for r in jump_rows
                    )
                    gs = layer_plan.jump_group_size if chunk_has_jump else 128
                    qw = AtomicOps.quantize_uniform(
                        w, bits=layer_plan.base_bits, group_size=gs,
                    )
                elif layer_plan.method == "uniform":
                    qw = AtomicOps.quantize_uniform(
                        w, bits=layer_plan.base_bits, group_size=128,
                    )
                elif layer_plan.method == "nf4":
                    qw = AtomicOps.quantize_nf4(
                        w, bits=layer_plan.base_bits, group_size=128,
                    )
                elif layer_plan.method == "outlier_split":
                    outlier_map = AtomicPrimitives.detect_outliers(
                        w, threshold_sigma=self.config.outlier_threshold_sigma,
                    )
                    if layer_plan.protect_mask:
                        for idx in layer_plan.protect_mask:
                            if row_start <= idx < row_end:
                                outlier_map.mask[idx - row_start] = True
                    if row_start == 0:
                        logger.info(
                            "outlier_split: layer=%s module=%s outlier_ratio=%.2f%% "
                            "(%d/%d rows at %dbit, rest at %dbit)",
                            layer_idx, name,
                            outlier_map.outlier_ratio * 100,
                            outlier_map.outlier_count, w.shape[0],
                            layer_plan.high_bits, layer_plan.base_bits,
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
                            if row_start <= idx < row_end:
                                bits_map[idx - row_start] = layer_plan.high_bits

                    qw = AtomicOps.quantize_neuron_mixed(w, bits_map)
                else:
                    qw = AtomicOps.quantize_uniform(w, bits=layer_plan.base_bits)

                w_deq = AtomicOps.dequantize(qw).to(device).float()

                if awq_scale is not None:
                    w_deq = w_deq / awq_scale.to(device).unsqueeze(0)

                w_for_mse = w_orig if awq_scale is not None else w
                mse_tensor = ((w_for_mse - w_deq) ** 2).mean(dim=1)
                neuron_mse = mse_tensor.tolist()
                module_neuron_mse.extend(neuron_mse)
                layer_mse_sum += float(mse_tensor.mean().item())
                layer_mse_count += 1

                module.weight.data[row_start:row_end] = (
                    w_deq.to(module.weight.dtype).to(module.weight.device)
                )
                packed_chunks.append(
                    PackedWeightChunk(
                        row_start=row_start,
                        row_end=row_end,
                        qweight=qw,
                        bias=(
                            module.bias.data[row_start:row_end]
                            if module.bias is not None else None
                        ),
                    )
                )

                del w, qw, w_deq, mse_tensor
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

            per_neuron_errors[module_key] = module_neuron_mse
            logger.info(
                "Phase 2 module done: layer=%s module=%s elapsed=%.2fs chunks=%s mean_mse=%.2e",
                layer_idx if layer_idx is not None else "?",
                name,
                time.perf_counter() - module_start,
                total_chunks,
                sum(module_neuron_mse) / max(len(module_neuron_mse), 1),
            )
            if self.config.weight_runtime_mode == "packed_fake_kernel":
                replace_module(
                    layer,
                    name,
                    PackedLinearAdapter(
                        in_features=module.in_features,
                        out_features=module.out_features,
                        chunks=packed_chunks,
                        awq_scale=awq_scale.cpu() if awq_scale is not None else None,
                        runtime=self.config.weight_runtime_mode,
                    ),
                )

        layer_mean_mse = layer_mse_sum / max(layer_mse_count, 1)
        return per_neuron_errors, layer_mean_mse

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
                            max_length=self.config.fp_trace_max_length,
                        )
        return None

    @staticmethod
    def _get_decoder_layers(model) -> list:
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return list(model.model.layers)
        if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            return list(model.transformer.h)
        raise ValueError("Cannot find decoder layers in model architecture")

    def _find_optimal_awq_scale(
        self,
        w: "torch.Tensor",
        act_scales: "torch.Tensor",
        bits: int,
        group_size: int = 128,
        n_grid: int = 20,
    ) -> "torch.Tensor":
        """Grid search 最优 AWQ alpha，返回 per-column scale tensor.

        Uses activation-weighted MSE (approximating output error) as the
        loss, matching AWQ's insight that channel importance depends on
        activation magnitude, not just weight magnitude.
        """
        import torch

        act_s = act_scales.to(w.device).float().clamp(min=1e-8)
        w_s = w.abs().amax(dim=0).clamp(min=1e-8)
        act_weight = act_s.pow(2).unsqueeze(0)

        base_qw = AtomicOps.quantize_uniform(w, bits, group_size)
        base_err = (w - AtomicOps.dequantize(base_qw).to(w.device).float())
        base_mse = (base_err ** 2 * act_weight).mean().item()
        del base_qw, base_err

        best_mse = base_mse
        best_scale = torch.ones(w.shape[1], device=w.device)
        best_alpha = 0.0

        for i in range(1, n_grid + 1):
            alpha = i / n_grid
            s = (act_s.pow(alpha) / w_s.pow(1 - alpha)).clamp(min=1e-4)
            s = s / (s.max() * s.min()).sqrt()
            w_scaled = w * s.unsqueeze(0)
            qw = AtomicOps.quantize_uniform(w_scaled, bits, group_size)
            w_deq = AtomicOps.dequantize(qw).to(w.device).float() / s.unsqueeze(0)
            mse = ((w - w_deq) ** 2 * act_weight).mean().item()
            if mse < best_mse:
                best_mse = mse
                best_scale = s.clone()
                best_alpha = alpha
            del qw, w_deq, w_scaled

        reduction = (1 - best_mse / max(base_mse, 1e-12)) * 100
        logger.info(
            "AWQ scale search: best_alpha=%.2f, mse_reduction=%.1f%%",
            best_alpha, reduction,
        )
        return best_scale.cpu()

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
