#!/usr/bin/env python
"""E1: 跳变曲线对比实验 — Uniform vs WSQ 逐层激活误差传播.

对比两种量化方法在逐层推进中的误差累积和跳变行为:
- Uniform (对称 RTN 4-bit): 预期出现明显跳变
- WSQ (Lloyd-Max 4-bit): 预期跳变消失或大幅减弱

输出:
- 逐层激活 MSE / cosine sim / 误差放大率
- 逐模块权重 MSE 分布
- JSON 数据 + 文本报告

Usage:
    python scripts/exp_jump_comparison.py
    python scripts/exp_jump_comparison.py --layers 40 --model /path/to/fp16
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("jump_comparison")

LINEAR_KEYS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    parser = argparse.ArgumentParser(description="E1: Jump curve comparison")
    parser.add_argument("--model", type=str, default="/home/wangsf/maosw/used/model/qwen3_14B")
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--calib-text", type=str, default="eval/general/wikitext2/raw/test.txt")
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--output", type=str, default="./results/jump_comparison.json")
    return parser.parse_args()


def get_calib_input(tokenizer, text_path, max_len=512):
    """准备校准输入用于 forward pass."""
    import torch

    if os.path.exists(text_path):
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = "The quick brown fox jumps over the lazy dog. " * 100

    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 100]
    calib_text = " ".join(lines[:10])[:5000]

    inputs = tokenizer(calib_text, return_tensors="pt", truncation=True, max_length=max_len)
    logger.info(f"Calibration input: {inputs['input_ids'].shape[1]} tokens")
    return inputs


def capture_layer_outputs(model, inputs, device, num_layers):
    """单次 forward pass, 用 hook 捕获每层输出."""
    import torch

    layer_outputs = {}

    def make_hook(idx):
        def hook_fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            layer_outputs[idx] = h.detach().cpu().float()
        return hook_fn

    decoder_layers = model.model.layers
    hooks = []
    for i in range(min(num_layers, len(decoder_layers))):
        h = decoder_layers[i].register_forward_hook(make_hook(i))
        hooks.append(h)

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.no_grad():
        model(input_ids, attention_mask=attention_mask)

    for h in hooks:
        h.remove()

    return layer_outputs


def quantize_all_layers_inplace(model, method, num_layers, group_size=128, bits=4):
    """原地量化所有层, 返回逐模块权重 MSE."""
    import torch
    import torch.nn as nn
    from quant_agent.atomic.ops import AtomicOps

    decoder_layers = model.model.layers
    per_layer_weight_mse = {}

    for layer_idx in range(min(num_layers, len(decoder_layers))):
        layer = decoder_layers[layer_idx]
        module_mses = {}

        for name, module in layer.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            key = name.split(".")[-1] if "." in name else name
            if key not in LINEAR_KEYS:
                continue

            w = module.weight.data.float()

            if method == "uniform":
                qw = AtomicOps.quantize_uniform(w, bits=bits, group_size=group_size)
            elif method == "wsq":
                qw = AtomicOps.quantize_wsq(w, bits=bits, group_size=group_size)
            else:
                raise ValueError(f"Unknown method: {method}")

            w_deq = AtomicOps.dequantize(qw).float()
            mse = ((w - w_deq) ** 2).mean().item()
            module_mses[key] = mse

            module.weight.data = w_deq.to(module.weight.dtype)

        per_layer_weight_mse[layer_idx] = module_mses

        if layer_idx % 10 == 0 or layer_idx == num_layers - 1:
            avg_mse = sum(module_mses.values()) / max(len(module_mses), 1)
            logger.info(f"  Layer {layer_idx}/{num_layers}: {method} quantized, avg_weight_mse={avg_mse:.2e}")

    return per_layer_weight_mse


def compute_layer_errors(fp_outputs, quant_outputs, num_layers):
    """计算逐层激活误差."""
    import torch

    results = []
    for i in range(num_layers):
        if i not in fp_outputs or i not in quant_outputs:
            continue

        fp_h = fp_outputs[i]
        q_h = quant_outputs[i]

        diff = fp_h - q_h
        mse = (diff ** 2).mean().item()

        fp_flat = fp_h.reshape(-1)
        q_flat = q_h.reshape(-1)
        cos = torch.nn.functional.cosine_similarity(
            fp_flat.unsqueeze(0), q_flat.unsqueeze(0)
        ).item()

        rel_err = diff.norm().item() / (fp_h.norm().item() + 1e-12)

        results.append({
            "layer_idx": i,
            "activation_mse": mse,
            "activation_cosine": cos,
            "relative_error": rel_err,
        })

    for i in range(1, len(results)):
        prev_mse = results[i - 1]["activation_mse"]
        curr_mse = results[i]["activation_mse"]
        results[i]["error_amplification"] = curr_mse / max(prev_mse, 1e-15)
        results[i]["error_gradient"] = curr_mse - prev_mse

    if results:
        results[0]["error_amplification"] = 1.0
        results[0]["error_gradient"] = 0.0

    return results


def detect_jumps(layer_errors, method="iqr"):
    """用 IQR 方法检测跳变层."""
    import numpy as np

    gradients = [r["error_gradient"] for r in layer_errors if "error_gradient" in r]
    if len(gradients) < 4:
        return []

    g = np.array(gradients)
    q1, q3 = np.percentile(g, 25), np.percentile(g, 75)
    iqr = q3 - q1
    threshold = q3 + 1.5 * iqr

    jump_layers = []
    for r in layer_errors:
        if r.get("error_gradient", 0) > threshold:
            jump_layers.append(r["layer_idx"])

    return jump_layers


def per_neuron_attribution(model, tokenizer, inputs, target_layer, num_layers, group_size, device, bits=4):
    """E5: Per-neuron activation MSE attribution for a specific layer.

    Returns:
        - per_neuron_mse: dict[module_name -> list of per-neuron MSE]
        - outlier_neurons: dict[module_name -> list of (neuron_idx, mse)]
    """
    import torch
    import copy
    from quant_agent.atomic.ops import AtomicOps

    logger.info(f"=== E5: Per-neuron attribution for Layer {target_layer} ===")

    # Capture FP16 output
    fp_out = {}
    def hook_fp(module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        fp_out["h"] = h.detach().cpu().float()

    layer = model.model.layers[target_layer]
    h = layer.register_forward_hook(hook_fp)
    input_ids = inputs["input_ids"].to(device)
    attn = inputs.get("attention_mask")
    if attn is not None: attn = attn.to(device)

    model = model.to(device)
    with torch.no_grad():
        model(input_ids, attention_mask=attn)
    h.remove()
    fp_h = fp_out["h"]
    model.cpu()
    if device == "cuda": torch.cuda.empty_cache()

    results = {}

    for method in ["uniform", "wsq"]:
        # Quantize only target layer
        layer = model.model.layers[target_layer]
        orig_weights = {}
        for name, module in layer.named_modules():
            if not hasattr(module, 'weight') or module.weight.dim() != 2:
                continue
            key = name.split(".")[-1] if "." in name else name
            if key not in LINEAR_KEYS:
                continue
            orig_weights[key] = module.weight.data.clone()
            w = module.weight.data.float()
            if method == "uniform":
                qw = AtomicOps.quantize_uniform(w, bits=bits, group_size=group_size)
            else:
                qw = AtomicOps.quantize_wsq(w, bits=bits, group_size=group_size)
            w_deq = AtomicOps.dequantize(qw).float()
            module.weight.data = w_deq.to(module.weight.dtype)

        # Forward and capture
        q_out = {}
        def hook_q(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            q_out["h"] = h.detach().cpu().float()

        h = layer.register_forward_hook(hook_q)
        model = model.to(device)
        with torch.no_grad():
            model(input_ids, attention_mask=attn)
        h.remove()
        q_h = q_out["h"]
        model.cpu()
        if device == "cuda": torch.cuda.empty_cache()

        # Per-neuron MSE: [batch, seq, hidden] -> mean over batch,seq
        diff = fp_h - q_h  # [B, T, D]
        per_neuron_mse = (diff ** 2).mean(dim=(0, 1)).numpy()  # [D]

        # Find outlier neurons (top 1% by MSE)
        import numpy as np
        threshold = np.percentile(per_neuron_mse, 99)
        outlier_idx = np.where(per_neuron_mse > threshold)[0]
        outliers = [(int(idx), float(per_neuron_mse[idx])) for idx in outlier_idx]
        outliers.sort(key=lambda x: -x[1])

        results[method] = {
            "per_neuron_mse": per_neuron_mse.tolist(),
            "outlier_neurons": outliers[:20],  # top 20
            "total_mse": float(per_neuron_mse.mean()),
        }

        # Restore weights
        layer = model.model.layers[target_layer]
        for name, module in layer.named_modules():
            key = name.split(".")[-1] if "." in name else name
            if key in orig_weights:
                module.weight.data = orig_weights[key]

        logger.info(f"  {method}: total_mse={results[method]['total_mse']:.6e}, "
                    f"outliers={len(outliers)}")

    # Also check weight distribution of outlier neurons
    layer = model.model.layers[target_layer]
    weight_stats = {}
    for name, module in layer.named_modules():
        if not hasattr(module, 'weight') or module.weight.dim() != 2:
            continue
        key = name.split(".")[-1] if "." in name else name
        if key not in LINEAR_KEYS:
            continue
        w = module.weight.data.float()
        # Per-output-neuron weight stats
        w_mean = w.mean(dim=1).numpy()
        w_std = w.std(dim=1).numpy()
        w_max = w.abs().amax(dim=1).numpy()
        weight_stats[key] = {
            "mean": w_mean.tolist(),
            "std": w_std.tolist(),
            "max_abs": w_max.tolist(),
        }

    return results, weight_stats


def run_single_method(model, tokenizer, inputs, method, num_layers, group_size, device, bits=4):
    """对单种方法执行: 量化 + forward + 误差分析."""
    import torch
    import copy

    logger.info(f"=== Running {method.upper()} quantization ===")

    logger.info(f"  Cloning model weights for {method}...")
    original_state = {}
    decoder_layers = model.model.layers
    for i in range(min(num_layers, len(decoder_layers))):
        layer = decoder_layers[i]
        original_state[i] = {}
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                key = name.split(".")[-1] if "." in name else name
                if key in LINEAR_KEYS:
                    original_state[i][f"{name}.weight"] = module.weight.data.clone()

    logger.info(f"  Quantizing {num_layers} layers with {method}...")
    t0 = time.time()
    weight_mses = quantize_all_layers_inplace(model, method, num_layers, group_size, bits=bits)
    quant_time = time.time() - t0
    logger.info(f"  Quantization done in {quant_time:.1f}s")

    logger.info(f"  Running quantized forward pass...")
    model_on_device = model.to(device)
    quant_outputs = capture_layer_outputs(model_on_device, inputs, device, num_layers)
    model.cpu()
    if device == "cuda":
        torch.cuda.empty_cache()

    logger.info(f"  Restoring original weights...")
    for i in range(min(num_layers, len(decoder_layers))):
        layer = decoder_layers[i]
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                wkey = f"{name}.weight"
                if i in original_state and wkey in original_state[i]:
                    module.weight.data = original_state[i][wkey]
    del original_state
    gc.collect()

    return quant_outputs, weight_mses, quant_time


def print_report(results):
    """打印文本报告."""
    print("\n" + "=" * 100)
    print("E1: Jump Degradation Curve Comparison — Uniform vs WSQ")
    print("=" * 100)

    print(f"\nModel: {results['model']}")
    print(f"Layers: {results['num_layers']}, Group size: {results['group_size']}")
    print(f"Calibration tokens: {results.get('calib_tokens', '?')}")

    for method in ["uniform", "wsq"]:
        data = results[method]
        errors = data["layer_errors"]
        jumps = data["jump_layers"]

        print(f"\n{'─' * 100}")
        print(f"Method: {method.upper()} | Quant time: {data['quant_time']:.1f}s | Jump layers: {jumps}")
        print(f"{'─' * 100}")
        print(f"{'Layer':>5} {'Act MSE':>12} {'Cosine':>10} {'RelErr':>10} {'Amplify':>10} {'Gradient':>12} {'Jump':>5}")
        print(f"{'─' * 5} {'─' * 12} {'─' * 10} {'─' * 10} {'─' * 10} {'─' * 12} {'─' * 5}")

        for r in errors:
            jump_mark = " <<<" if r["layer_idx"] in jumps else ""
            print(
                f"{r['layer_idx']:5d} "
                f"{r['activation_mse']:12.4e} "
                f"{r['activation_cosine']:10.6f} "
                f"{r['relative_error']:10.6f} "
                f"{r.get('error_amplification', 1.0):10.4f} "
                f"{r.get('error_gradient', 0.0):12.4e} "
                f"{jump_mark}"
            )

    u_errors = results["uniform"]["layer_errors"]
    n_errors = results["wsq"]["layer_errors"]
    u_jumps = results["uniform"]["jump_layers"]
    n_jumps = results["wsq"]["jump_layers"]

    print(f"\n{'=' * 100}")
    print("COMPARISON SUMMARY")
    print(f"{'=' * 100}")

    u_final_mse = u_errors[-1]["activation_mse"] if u_errors else 0
    n_final_mse = n_errors[-1]["activation_mse"] if n_errors else 0
    u_mean_mse = sum(r["activation_mse"] for r in u_errors) / max(len(u_errors), 1)
    n_mean_mse = sum(r["activation_mse"] for r in n_errors) / max(len(n_errors), 1)
    u_max_amp = max((r.get("error_amplification", 1.0) for r in u_errors), default=1.0)
    n_max_amp = max((r.get("error_amplification", 1.0) for r in n_errors), default=1.0)

    print(f"\n  {'Metric':<30} {'Uniform':>15} {'WSQ':>15} {'WSQ/Uniform':>15}")
    print(f"  {'─' * 30} {'─' * 15} {'─' * 15} {'─' * 15}")
    print(f"  {'Final layer act MSE':<30} {u_final_mse:15.4e} {n_final_mse:15.4e} {n_final_mse/max(u_final_mse,1e-15):15.1%}")
    print(f"  {'Mean act MSE':<30} {u_mean_mse:15.4e} {n_mean_mse:15.4e} {n_mean_mse/max(u_mean_mse,1e-15):15.1%}")
    print(f"  {'Max error amplification':<30} {u_max_amp:15.4f} {n_max_amp:15.4f}")
    print(f"  {'Jump layers (IQR)':<30} {len(u_jumps):15d} {len(n_jumps):15d}")
    print(f"  {'Jump layer indices':<30} {str(u_jumps):>15} {str(n_jumps):>15}")

    print(f"\n  Weight MSE comparison (mean across modules per layer):")
    print(f"  {'Layer':>5} {'Uniform':>12} {'WSQ':>12} {'WSQ/Uni':>10}")
    u_wmse = results["uniform"]["weight_mses"]
    n_wmse = results["wsq"]["weight_mses"]
    for layer_idx in sorted(set(list(u_wmse.keys()) + list(n_wmse.keys())), key=int):
        layer_idx_str = str(layer_idx)
        u_avg = sum(u_wmse.get(layer_idx_str, {}).values()) / max(len(u_wmse.get(layer_idx_str, {})), 1)
        n_avg = sum(n_wmse.get(layer_idx_str, {}).values()) / max(len(n_wmse.get(layer_idx_str, {})), 1)
        ratio = n_avg / max(u_avg, 1e-15)
        print(f"  {layer_idx_str:>5} {u_avg:12.4e} {n_avg:12.4e} {ratio:10.1%}")

    print(f"\n{'=' * 100}")


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    logger.info(f"Loading tokenizer from {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    logger.info(f"Loading FP16 model from {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True,
    )
    model.eval()

    total_layers = len(model.model.layers)
    num_layers = min(args.layers, total_layers)
    logger.info(f"Model has {total_layers} layers, testing {num_layers}")

    inputs = get_calib_input(tokenizer, args.calib_text, args.max_seq_len)

    logger.info("=== FP16 Baseline Forward Pass ===")
    model_on_device = model.to(device)
    fp_outputs = capture_layer_outputs(model_on_device, inputs, device, num_layers)
    model.cpu()
    if device == "cuda":
        torch.cuda.empty_cache()
    logger.info(f"Captured {len(fp_outputs)} layer outputs")

    results = {
        "model": args.model,
        "num_layers": num_layers,
        "group_size": args.group_size,
        "calib_tokens": inputs["input_ids"].shape[1],
    }

    for method in ["uniform", "wsq"]:
        quant_outputs, weight_mses, quant_time = run_single_method(
            model, tokenizer, inputs, method, num_layers, args.group_size, device, bits=args.bits,
        )

        layer_errors = compute_layer_errors(fp_outputs, quant_outputs, num_layers)
        jump_layers = detect_jumps(layer_errors)

        weight_mses_str = {str(k): v for k, v in weight_mses.items()}

        results[method] = {
            "layer_errors": layer_errors,
            "jump_layers": jump_layers,
            "weight_mses": weight_mses_str,
            "quant_time": quant_time,
        }

        logger.info(f"{method.upper()}: {len(jump_layers)} jump layers detected: {jump_layers}")

        del quant_outputs
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    del fp_outputs
    gc.collect()

    # E5: Per-neuron attribution for jump layers
    if "uniform" in results and results["uniform"]["jump_layers"]:
        jump_layer = results["uniform"]["jump_layers"][0]  # first jump layer
        logger.info(f"\n=== E5: Per-neuron attribution for jump layer {jump_layer} ===")
        neuron_results, weight_stats = per_neuron_attribution(
            model, tokenizer, inputs, jump_layer, num_layers, args.group_size, device, bits=args.bits
        )
        results["e5_neuron_attribution"] = {
            "target_layer": jump_layer,
            "neuron_mse": neuron_results,
            "weight_stats": weight_stats,
        }

    print_report(results)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
