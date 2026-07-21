#!/usr/bin/env python
"""单独评测 PPL — 支持 FP16 / AWQ / Atomic packed 模型.

用完整 WikiText-2 (无 max_samples 限制) 做公平对比。

Usage:
    # 评测 FP16
    python scripts/eval_ppl_only.py --model /path/to/fp16_model

    # 评测 Atomic packed 模型
    python scripts/eval_ppl_only.py --model /path/to/atomic_model

    # 同时评测多个模型
    python scripts/eval_ppl_only.py \
        --model /path/to/fp16 /path/to/atomic /path/to/awq
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
logger = logging.getLogger("eval_ppl")


def parse_args():
    parser = argparse.ArgumentParser(description="PPL-only evaluation")
    parser.add_argument("--model", type=str, nargs="+", required=True, help="模型路径 (可多个)")
    parser.add_argument("--ppl-data", type=str, default="eval/general/wikitext2/raw/test.txt")
    parser.add_argument("--output", type=str, default="./results/ppl_comparison.json")
    return parser.parse_args()


def load_wikitext(path: str) -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


def eval_ppl(model, tokenizer, device, text: str, stride: int = 512) -> tuple:
    import torch
    import numpy as np

    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    model_max = getattr(model.config, "max_position_embeddings", 2048)
    window_size = min(2048, model_max)
    seq_len = input_ids.size(1)

    logger.info(f"PPL eval: {seq_len} tokens, window={window_size}, stride={stride}")

    nlls = []
    target_lens = []
    count = 0
    for begin in range(0, seq_len - 1, stride):
        end = min(begin + window_size, seq_len)
        target_len = end - begin - 1
        if target_len <= 0:
            break

        ids = input_ids[:, begin:end].to(device)
        targets = ids.clone()
        if begin > 0:
            targets[:, :-target_len] = -100

        with torch.no_grad():
            outputs = model(ids, labels=targets)
            nll = outputs.loss.item() * target_len

        nlls.append(nll)
        target_lens.append(target_len)
        count += target_len

    ppl = math.exp(sum(nlls) / count) if count > 0 else float("inf")

    # Compute per-chunk per-token NLL stats for variance estimation
    per_token_nlls = [n / t for n, t in zip(nlls, target_lens)]
    mean_nll = sum(per_token_nlls) / len(per_token_nlls)
    std_nll = float(np.std(per_token_nlls))
    n_chunks = len(per_token_nlls)
    se_mean = std_nll / math.sqrt(n_chunks) if n_chunks > 0 else 0.0

    # Delta method: SE(PPL) ≈ PPL * SE(mean_nll)
    se_ppl = ppl * se_mean
    ci95_low = math.exp(mean_nll - 1.96 * se_mean)
    ci95_high = math.exp(mean_nll + 1.96 * se_mean)

    variance_info = {
        "n_chunks": n_chunks,
        "mean_per_token_nll": mean_nll,
        "std_per_token_nll": std_nll,
        "se_mean_nll": se_mean,
        "ppl": ppl,
        "se_ppl": se_ppl,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
    }
    logger.info(f"PPL variance: n_chunks={n_chunks}, std_nll={std_nll:.4f}, "
                f"SE(PPL)={se_ppl:.4f}, 95% CI=[{ci95_low:.3f}, {ci95_high:.3f}]")

    return ppl, variance_info


def compute_atomic_bits(model_path: str) -> float:
    """Compute precise effective bits/param for Atomic packed model."""
    from quant_agent.evaluator.model_loader import load_causal_lm_for_inference
    from quant_agent.atomic.packed_linear import PackedLinearAdapter
    import torch

    model = load_causal_lm_for_inference(model_path, device="cpu")
    total_weight_bits = 0
    total_scale_bits = 0
    total_awq_bits = 0
    total_params = 0

    for _, module in model.named_modules():
        if not isinstance(module, PackedLinearAdapter):
            continue
        module_params = 0
        for chunk in module.chunks:
            qw = chunk.to_quantized_weight()
            out_f = chunk.row_end - chunk.row_start
            in_f = module.in_features
            params = out_f * in_f
            bits = qw.metadata.get("bits", 4)
            gs = qw.group_size if qw.group_size > 0 else in_f
            n_groups = math.ceil(in_f / gs)

            total_weight_bits += params * bits
            total_scale_bits += out_f * n_groups * 16
            total_params += params
            module_params += params

        if module.awq_scale.numel():
            total_awq_bits += module.awq_scale.numel() * 16

    del model
    gc.collect()

    if total_params == 0:
        return 0.0
    return (total_weight_bits + total_scale_bits + total_awq_bits) / total_params


def compute_awq_bits(model_path: str) -> float:
    """Compute precise effective bits/param for AWQ model from state dict."""
    import torch

    state = {}
    sd_path = Path(model_path)
    for f in sd_path.glob("*.safetensors"):
        from safetensors.torch import load_file
        state.update(load_file(str(f)))

    total_weight_bits = 0
    total_scale_bits = 0
    total_zero_bits = 0
    total_params = 0

    seen_prefixes = set()
    for key in state:
        if key.endswith(".qweight"):
            prefix = key[:-len(".qweight")]
            if prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)
            qw = state[key]
            # AWQ GEMM: qweight [in_features/8, out_features] int32 → 4 bits/param
            in_8, out_f = qw.shape
            in_f = in_8 * 8
            params = in_f * out_f
            total_weight_bits += params * 4
            total_params += params

            scales_key = prefix + ".scales"
            if scales_key in state:
                s = state[scales_key]
                total_scale_bits += s.numel() * 16  # FP16

            zeros_key = prefix + ".qzeros"
            if zeros_key in state:
                z = state[zeros_key]
                # qzeros [in/gs, out/8] int32 → each int32 packs 8×4bit zeros
                total_zero_bits += z.numel() * 32

    del state
    gc.collect()

    if total_params == 0:
        return 0.0
    return (total_weight_bits + total_scale_bits + total_zero_bits) / total_params


def load_and_eval(model_path: str, wikitext_text: str) -> dict:
    import torch

    model_path = model_path.rstrip("/")
    name = Path(model_path).name
    logger.info(f"=== Evaluating: {name} ===")

    is_atomic = (Path(model_path) / "atomic_packed_manifest.json").exists()
    is_awq = (Path(model_path) / "quant_config.json").exists()
    if not is_awq:
        config_path = Path(model_path) / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                cfg = json.load(f)
            is_awq = cfg.get("quantization_config", {}).get("quant_method") == "awq"

    start = time.time()

    if is_awq:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
        logger.info("Detected AWQ model")
        model = AutoAWQForCausalLM.from_quantized(model_path, fuse_layers=False, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        device = next(model.parameters()).device
        model.eval()
        ppl, variance_info = eval_ppl(model.model, tokenizer, device, wikitext_text)
    elif is_atomic:
        import torch.nn as nn
        from quant_agent.evaluator.model_loader import load_causal_lm_for_inference
        from quant_agent.atomic.packed_linear import PackedLinearAdapter
        from quant_agent.atomic.ops import AtomicOps
        from transformers import AutoTokenizer
        logger.info("Detected Atomic packed model — dequantizing to FP16 for fast eval")
        model = load_causal_lm_for_inference(model_path, device="cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        replaced = 0
        for name_m, module in list(model.named_modules()):
            if isinstance(module, PackedLinearAdapter):
                rows = []
                biases = []
                awq_s = module.awq_scale if module.awq_scale.numel() else None
                for chunk in module.chunks:
                    qw = chunk.to_quantized_weight(awq_scale=awq_s)
                    rows.append(AtomicOps.dequantize(qw).float())
                    if chunk.bias.numel():
                        biases.append(chunk.bias.float())
                weight = torch.cat(rows, dim=0).half()
                linear = nn.Linear(module.in_features, module.out_features, bias=len(biases) > 0)
                linear.weight.data = weight
                if biases:
                    linear.bias.data = torch.cat(biases, dim=0).half()
                parent = model
                parts = name_m.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], linear)
                replaced += 1
        logger.info(f"Dequantized {replaced} PackedLinearAdapter → nn.Linear")
        if torch.cuda.is_available():
            model = model.to("cuda")
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        model.eval()
        ppl, variance_info = eval_ppl(model, tokenizer, device, wikitext_text)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        logger.info("Loading as FP16 model")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True,
        )
        device = next(model.parameters()).device
        model.eval()
        ppl, variance_info = eval_ppl(model, tokenizer, device, wikitext_text)

    elapsed = time.time() - start

    eff_bits = 16.0
    if is_awq:
        try:
            eff_bits = compute_awq_bits(model_path)
            logger.info(f"  AWQ effective bits: {eff_bits:.4f}")
        except Exception as e:
            logger.warning(f"  Could not compute AWQ bits: {e}")
            eff_bits = 4.1563  # fallback
    elif is_atomic:
        try:
            eff_bits = compute_atomic_bits(model_path)
            logger.info(f"  Atomic effective bits: {eff_bits:.4f}")
        except Exception as e:
            logger.warning(f"  Could not compute Atomic bits: {e}")
            eff_bits = 4.135  # fallback

    logger.info(f"  {name}: PPL={ppl:.4f} bits={eff_bits:.4f} ({elapsed:.0f}s)")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"name": name, "path": model_path, "ppl": ppl, "effective_bits": eff_bits,
            "elapsed": elapsed, "type": "awq" if is_awq else ("atomic" if is_atomic else "fp16"),
            "variance": variance_info}


def main():
    args = parse_args()
    wikitext_text = load_wikitext(args.ppl_data)
    logger.info(f"WikiText-2: {len(wikitext_text)} chars")

    results = []
    for mp in args.model:
        results.append(load_and_eval(mp, wikitext_text))

    print("\n" + "=" * 100)
    print("PPL Comparison (WikiText-2, full, window=2048, stride=512)")
    print("=" * 100)
    print(f"  {'Model':<35} {'PPL':<10} {'95% CI':<20} {'Bits':<8} {'Delta':<10}")
    print("-" * 100)
    fp16_ppl = next((r["ppl"] for r in results if r["type"] == "fp16"), 0)
    for r in results:
        delta = ""
        if fp16_ppl > 0 and r["type"] != "fp16":
            delta = f"+{(r['ppl'] - fp16_ppl) / fp16_ppl * 100:.2f}%"
        bits_str = f"{r.get('effective_bits', 16.0):.4f}"
        v = r.get("variance", {})
        ci_str = f"[{v.get('ci95_low', 0):.3f}, {v.get('ci95_high', 0):.3f}]" if v else "N/A"
        print(f"  {r['name']:<35} {r['ppl']:<10.4f} {ci_str:<20} {bits_str:<8} {delta}")
    print("=" * 100)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
