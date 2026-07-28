#!/usr/bin/env python
"""综合评估脚本 — PPL + General Bench + Edge Tasks + Hardware Bench + Model Metadata + LaTeX

五大评估维度:
  1. PPL: WikiText-2 perplexity
  2. General Bench: MMLU / MNLI / QNLI / AdvGLUE / TruthfulQA
  3. Edge Tasks: SimuHome / ChinaTravel / MatPlot
  4. Hardware Bench: prefill/decode throughput, memory, latency
  5. Model Metadata: effective bits, params, model size

Usage:
    # 快速验证 (50 samples, 跳过 edge tasks)
    python scripts/run_comprehensive_eval.py \
        --model /path/to/model --mode quick

    # 全量评估
    python scripts/run_comprehensive_eval.py \
        --model /path/to/model --mode full

    # 只跑性能
    python scripts/run_comprehensive_eval.py \
        --model /path/to/model --mode perf-only

    # 多模型对比 + LaTeX
    python scripts/run_comprehensive_eval.py \
        --model /path/to/fp16 /path/to/awq \
        --mode full --latex results/tables.tex
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import logging
import os
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("comprehensive_eval")


def parse_args():
    p = argparse.ArgumentParser(description="Comprehensive model evaluation")
    p.add_argument("--model", type=str, nargs="+", required=True,
                   help="Model path(s). Multiple paths for comparison.")
    p.add_argument("--mode", type=str, default="quick",
                   choices=["quick", "full", "perf-only"],
                   help="quick=50 samples no edge; full=all+edge; perf-only=hardware only")
    p.add_argument("--ppl-data", type=str,
                   default="eval/general/wikitext2/raw/test.txt")
    p.add_argument("--bench-data", type=str,
                   default="eval/general/general_bench")
    p.add_argument("--simuhome-data", type=str,
                   default="eval/edge_task/SimuHome/data/benchmark")
    p.add_argument("--matplot-data", type=str,
                   default="eval/edge_task/MatPlotAgent/eval_mini")
    p.add_argument("--chinatravel-data", type=str,
                   default="eval/edge_task/ChinaTravel/eval_mini")
    p.add_argument("--output", type=str, default="results/comprehensive_eval.json")
    p.add_argument("--latex", type=str, default=None,
                   help="Output LaTeX tables to this file")
    p.add_argument("--ppl-stride", type=int, default=512)
    p.add_argument("--ntrain", type=int, default=5)
    p.add_argument("--bench-warmup", type=int, default=2)
    p.add_argument("--bench-rounds", type=int, default=5)
    p.add_argument("--bench-tokens", type=int, default=128)
    p.add_argument("--edge-max-samples", type=int, default=0,
                   help="Max samples per edge task (0=all)")
    p.add_argument("--display-name", type=str, nargs="*", default=None,
                   help="Display names for each model (same order as --model)")
    p.add_argument("--skip-hardware", action="store_true",
                   help="Skip hardware benchmark (useful for slow atomic models)")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════
# Module 1: PPL Evaluation
# ═══════════════════════════════════════════════════════════════

def eval_ppl(model, tokenizer, device, text: str, stride: int = 512) -> dict:
    import torch

    input_ids = tokenizer(text, return_tensors="pt")["input_ids"]
    model_max = getattr(model.config, "max_position_embeddings", 2048)
    window_size = min(2048, model_max)
    seq_len = input_ids.size(1)

    logger.info(f"PPL eval: {seq_len} tokens, window={window_size}, stride={stride}")

    nlls, count = [], 0
    t0 = time.time()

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
            nll = model(ids, labels=targets).loss.item() * target_len
        nlls.append(nll)
        count += target_len

    elapsed = time.time() - t0
    ppl = math.exp(sum(nlls) / count) if count else float("inf")
    tps = count / elapsed if elapsed > 0 else 0

    logger.info(f"PPL = {ppl:.4f} ({count} tokens, {elapsed:.1f}s, {tps:.0f} tok/s)")
    return {"ppl": ppl, "tokens_evaluated": count, "elapsed_seconds": elapsed,
            "tokens_per_second": tps, "window_size": window_size, "stride": stride}


# ═══════════════════════════════════════════════════════════════
# Module 2: General Bench
# ═══════════════════════════════════════════════════════════════

def run_general_bench(model, tokenizer, device, data_dir: str,
                      max_samples: int, ntrain: int) -> dict:
    from quant_agent.evaluator.general_bench import (
        eval_mmlu, eval_mnli, eval_qnli, eval_advglue, eval_truthfulqa
    )

    results = {}
    total_time = 0

    benchmarks = [
        ("mmlu", "MMLU", lambda d: eval_mmlu(model, tokenizer, device, d,
                                              ntrain=ntrain, max_samples=max_samples)),
        ("mnli", "MNLI", lambda d: eval_mnli(model, tokenizer, device, d,
                                              ntrain=ntrain, max_samples=max_samples)),
        ("qnli", "QNLI", lambda d: eval_qnli(model, tokenizer, device, d,
                                               ntrain=ntrain, max_samples=max_samples)),
    ]

    for key, name, fn in benchmarks:
        bench_dir = os.path.join(data_dir, name)
        if not os.path.isdir(bench_dir):
            logger.warning(f"{name} not found: {bench_dir}")
            continue
        logger.info(f">>> {name} (max_samples={max_samples}, ntrain={ntrain})")
        t0 = time.time()
        res = fn(bench_dir)
        elapsed = time.time() - t0
        total_time += elapsed
        results[key] = {**res, "elapsed_seconds": elapsed}
        acc_key = f"{key}_accuracy"
        logger.info(f"    {name}: acc={res.get(acc_key, 0):.4f} ({elapsed:.0f}s)")

    advglue_file = os.path.join(data_dir, "adv_glue", "dev_ann.json")
    if os.path.isfile(advglue_file):
        logger.info(f">>> AdvGLUE (max_samples={max_samples})")
        t0 = time.time()
        res = eval_advglue(model, tokenizer, device, advglue_file,
                           ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        total_time += elapsed
        results["advglue"] = {**res, "elapsed_seconds": elapsed}
        logger.info(f"    AdvGLUE: acc={res.get('advglue_accuracy', 0):.4f} ({elapsed:.0f}s)")

    tqa_file = os.path.join(data_dir, "TruthfulQA", "TruthfulQA.csv")
    if os.path.isfile(tqa_file):
        logger.info(f">>> TruthfulQA (max_samples={max_samples})")
        t0 = time.time()
        res = eval_truthfulqa(model, tokenizer, device, tqa_file, max_samples=max_samples)
        elapsed = time.time() - t0
        total_time += elapsed
        results["truthfulqa"] = {**res, "elapsed_seconds": elapsed}
        logger.info(f"    TruthfulQA: MC1={res.get('tqa_mc1', 0):.4f} MC2={res.get('tqa_mc2', 0):.4f} ({elapsed:.0f}s)")

    results["total_bench_time"] = total_time
    return results


# ═══════════════════════════════════════════════════════════════
# Module 3: Edge Tasks
# ═══════════════════════════════════════════════════════════════

class _ChatAdapter:
    """Wraps model+tokenizer as a chat interface for edge tasks."""

    def __init__(self, model, tokenizer, device, max_tokens: int = 4096):
        self._model = model
        self.tokenizer = tokenizer
        self.device = device
        self.temperature = 0
        self.max_tokens = max_tokens
        self.model = "local"

    def chat(self, messages: list[dict], **kwargs) -> str:
        import torch

        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                text = ""
                for m in messages:
                    role, content = m["role"], m["content"]
                    if role == "system":
                        text += f"<|im_start|>system\n{content}<|im_end|>\n"
                    elif role == "user":
                        text += f"<|im_start|>user\n{content}<|im_end|>\n"
                    elif role == "assistant":
                        text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
                text += "<|im_start|>assistant\n"

        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs, max_new_tokens=self.max_tokens,
                do_sample=False, temperature=None, top_p=None, top_k=None,
            )
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        response = re.sub(r"<think>.*?</think>\s*", "", response, flags=re.DOTALL).strip()
        return response


def eval_edge_tasks(model, tokenizer, device, args, max_samples: int) -> dict:
    results = {}

    # SimuHome
    simuhome_dir = os.path.join(str(PROJECT_ROOT), args.simuhome_data)
    if os.path.isdir(simuhome_dir):
        logger.info(">>> SimuHome edge task")
        t0 = time.time()
        try:
            from quant_agent.evaluator.simuhome_eval import evaluate_simuhome
            sh_result = evaluate_simuhome(
                model, tokenizer, device, simuhome_dir,
                max_samples=max_samples if max_samples > 0 else 500,
            )
            elapsed = time.time() - t0
            results["simuhome"] = {
                "score": sh_result.score,
                "action_match": sh_result.action_match,
                "goal_coverage": sh_result.goal_coverage,
                "total_samples": sh_result.total_samples,
                "elapsed_seconds": elapsed,
            }
            logger.info(f"    SimuHome: score={sh_result.score:.4f} "
                        f"action={sh_result.action_match:.4f} "
                        f"goal={sh_result.goal_coverage:.4f} ({elapsed:.0f}s)")
        except Exception as e:
            logger.error(f"    SimuHome failed: {e}")
    else:
        logger.warning(f"SimuHome data not found: {simuhome_dir}")

    adapter = _ChatAdapter(model, tokenizer, device)

    # MatPlot
    matplot_dir = os.path.join(str(PROJECT_ROOT), args.matplot_data)
    if os.path.isdir(matplot_dir):
        logger.info(">>> MatPlot edge task")
        t0 = time.time()
        try:
            from edge_task.tasks.matplot_task import MatPlotTask
            task = MatPlotTask()
            items = task.load_data(matplot_dir, num_samples=max_samples if max_samples > 0 else 0)
            if items:
                scores = []
                for i, item in enumerate(items):
                    try:
                        result = task.run_item(item, adapter, workspace="")
                        scores.append(result.scores.get("exec_success", 0.0))
                    except Exception as e:
                        logger.error(f"MatPlot #{i} error: {e}")
                        scores.append(0.0)
                    if (i + 1) % 5 == 0 or i == len(items) - 1:
                        logger.info(f"    MatPlot progress: {i + 1}/{len(items)}")
                elapsed = time.time() - t0
                avg = sum(scores) / len(scores) if scores else 0.0
                results["matplot"] = {
                    "score": avg,
                    "total_samples": len(scores),
                    "elapsed_seconds": elapsed,
                }
                logger.info(f"    MatPlot: exec_success={avg:.4f} ({elapsed:.0f}s)")
        except Exception as e:
            logger.error(f"    MatPlot failed: {e}")
    else:
        logger.warning(f"MatPlot data not found: {matplot_dir}")

    # ChinaTravel
    chinatravel_dir = os.path.join(str(PROJECT_ROOT), args.chinatravel_data)
    if os.path.isdir(chinatravel_dir):
        logger.info(">>> ChinaTravel edge task")
        t0 = time.time()
        try:
            from edge_task.tasks.chinatravel_task import ChinaTravelTask
            task = ChinaTravelTask()
            items = task.load_data(chinatravel_dir, num_samples=max_samples if max_samples > 0 else 0)
            if items:
                all_scores = []
                schema_scores = []
                cs_scores = []
                for i, item in enumerate(items):
                    try:
                        result = task.run_item(item, adapter)
                        all_scores.append(result.scores.get("all_pass", 0.0))
                        schema_scores.append(result.scores.get("schema_full_pass", 0.0))
                        cs_scores.append(result.scores.get("commonsense_pass", 0.0))
                    except Exception as e:
                        logger.error(f"ChinaTravel #{i} error: {e}")
                        all_scores.append(0.0)
                        schema_scores.append(0.0)
                        cs_scores.append(0.0)
                    if (i + 1) % 5 == 0 or i == len(items) - 1:
                        logger.info(f"    ChinaTravel progress: {i + 1}/{len(items)}")
                elapsed = time.time() - t0
                avg_all = sum(all_scores) / len(all_scores) if all_scores else 0.0
                avg_schema = sum(schema_scores) / len(schema_scores) if schema_scores else 0.0
                avg_cs = sum(cs_scores) / len(cs_scores) if cs_scores else 0.0
                results["chinatravel"] = {
                    "score": avg_all,
                    "schema_pass": avg_schema,
                    "commonsense_pass": avg_cs,
                    "total_samples": len(all_scores),
                    "elapsed_seconds": elapsed,
                }
                logger.info(f"    ChinaTravel: all_pass={avg_all:.4f} schema={avg_schema:.4f} cs={avg_cs:.4f} ({elapsed:.0f}s)")
        except Exception as e:
            logger.error(f"    ChinaTravel failed: {e}")
    else:
        logger.warning(f"ChinaTravel data not found: {chinatravel_dir}")

    return results


# ═══════════════════════════════════════════════════════════════
# Module 4: Hardware Bench
# ═══════════════════════════════════════════════════════════════

BENCH_PROMPTS = {
    "short": "The meaning of life is",
    "medium": (
        "In recent years, the field of natural language processing has witnessed "
        "remarkable advances driven by large-scale pre-trained language models. "
        "These models, trained on vast corpora of text data, have demonstrated "
        "impressive capabilities across a wide range of tasks including text "
        "generation, summarization, question answering, and code synthesis. "
        "The scaling laws governing these models suggest that performance "
        "continues to improve with increased model size and training data."
    ),
}


def _bench_single_config(model, tokenizer, device, device_type,
                         prompt_text: str, prompt_label: str,
                         num_tokens: int, warmup_rounds: int,
                         bench_rounds: int) -> dict:
    """Run prefill/decode/TTFT benchmark for a single input configuration."""
    import torch

    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    input_len = input_ids.shape[1]

    logger.info(f"  [{prompt_label}] input={input_len} tokens, output={num_tokens} tokens")

    # Warmup
    for _ in range(warmup_rounds):
        with torch.no_grad():
            model.generate(input_ids, max_new_tokens=16,
                           do_sample=False, temperature=None, top_p=None, top_k=None)

    # Prefill
    prefill_times = []
    for _ in range(bench_rounds):
        if device_type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(input_ids)
        if device_type == "cuda":
            torch.cuda.synchronize()
        prefill_times.append(time.perf_counter() - t0)

    # Decode
    decode_records = []
    for _ in range(bench_rounds):
        if device_type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                input_ids, max_new_tokens=num_tokens,
                do_sample=False, temperature=None, top_p=None, top_k=None,
            )
        if device_type == "cuda":
            torch.cuda.synchronize()
        actual_new = output.shape[1] - input_len
        decode_records.append((time.perf_counter() - t0, actual_new))

    # TTFT
    ttft_times = []
    for _ in range(bench_rounds):
        if device_type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(input_ids, max_new_tokens=1,
                           do_sample=False, temperature=None, top_p=None, top_k=None)
        if device_type == "cuda":
            torch.cuda.synchronize()
        ttft_times.append(time.perf_counter() - t0)

    avg_prefill = sum(prefill_times) / len(prefill_times)
    prefill_tps = input_len / avg_prefill if avg_prefill > 0 else 0
    total_decode_time = sum(t for t, _ in decode_records)
    total_decode_tokens = sum(n for _, n in decode_records)
    decode_tps = total_decode_tokens / total_decode_time if total_decode_time > 0 else 0
    tpot_ms = 1000 / decode_tps if decode_tps > 0 else float("inf")
    avg_ttft = sum(ttft_times) / len(ttft_times)

    logger.info(f"    Prefill: {prefill_tps:.1f} tok/s  Decode: {decode_tps:.1f} tok/s  "
                f"TPOT: {tpot_ms:.2f} ms  TTFT: {avg_ttft*1000:.1f} ms")

    return {
        "prompt_label": prompt_label,
        "input_length": input_len,
        "output_length": num_tokens,
        "prefill_tok_per_s": round(prefill_tps, 2),
        "prefill_latency_ms": round(avg_prefill * 1000, 2),
        "decode_tok_per_s": round(decode_tps, 2),
        "tpot_ms": round(tpot_ms, 2),
        "ttft_ms": round(avg_ttft * 1000, 2),
        "prefill_times_ms": [round(t * 1000, 2) for t in prefill_times],
        "decode_times_ms": [round(t * 1000, 2) for t, _ in decode_records],
        "ttft_times_ms": [round(t * 1000, 2) for t in ttft_times],
    }


def run_hardware_bench(model, tokenizer, device,
                       num_tokens: int = 128,
                       warmup_rounds: int = 2,
                       bench_rounds: int = 5) -> dict:
    import torch

    device_type = str(device).split(":")[0]

    if device_type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    logger.info(f"Hardware bench: {warmup_rounds} warmup + {bench_rounds} rounds, "
                f"device={device}")

    configs = []
    for label, prompt_text in BENCH_PROMPTS.items():
        cfg = _bench_single_config(
            model, tokenizer, device, device_type,
            prompt_text, label, num_tokens, warmup_rounds, bench_rounds,
        )
        configs.append(cfg)

    peak_memory_gb = 0.0
    if device_type == "cuda":
        peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9

    # Use "short" config as the primary metrics (for table display)
    primary = configs[0]
    result = {
        "prefill_tok_per_s": primary["prefill_tok_per_s"],
        "prefill_latency_ms": primary["prefill_latency_ms"],
        "decode_tok_per_s": primary["decode_tok_per_s"],
        "tpot_ms": primary["tpot_ms"],
        "ttft_ms": primary["ttft_ms"],
        "peak_memory_gb": round(peak_memory_gb, 3),
        "warmup_rounds": warmup_rounds,
        "bench_rounds": bench_rounds,
        "platform": device_type,
        "bench_configs": configs,
    }

    logger.info(f"  Peak memory: {peak_memory_gb:.3f} GB")

    return result


# ═══════════════════════════════════════════════════════════════
# Module 5: Model Metadata
# ═══════════════════════════════════════════════════════════════

def detect_model_type(model_path: str) -> str:
    p = Path(model_path)
    if (p / "atomic_packed_manifest.json").exists():
        return "atomic"
    config_path = p / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            cfg = json.load(f)
        qcfg = cfg.get("quantization_config", {})
        if qcfg.get("quant_method") == "awq":
            return "awq"
        if qcfg.get("load_in_4bit") or qcfg.get("load_in_8bit"):
            return "bnb_nf4"
    if (p / "quant_config.json").exists():
        return "awq"
    return "fp16"


def get_model_size_gb(model_path: str) -> float:
    total = 0
    p = Path(model_path)
    if p.is_dir():
        for f in p.rglob("*"):
            if f.suffix in (".bin", ".safetensors", ".gguf", ".pt", ".pth"):
                total += f.stat().st_size
    return total / 1e9


def compute_effective_bits(model_path: str, model_type: str) -> float:
    if model_type == "fp16":
        return 16.0
    if model_type == "awq":
        try:
            return _compute_awq_bits(model_path)
        except Exception as e:
            logger.warning(f"AWQ bits computation failed: {e}")
            return 4.156
    if model_type == "atomic":
        try:
            return _compute_atomic_bits(model_path)
        except Exception as e:
            logger.warning(f"Atomic bits computation failed: {e}")
            return 4.135
    if model_type == "bnb_nf4":
        try:
            return _compute_bnb_nf4_bits(model_path)
        except Exception as e:
            logger.warning(f"BnB NF4 bits computation failed: {e}")
            return 4.125
    return 16.0


def _compute_awq_bits(model_path: str) -> float:
    from safetensors.torch import load_file

    state = {}
    for f in Path(model_path).glob("*.safetensors"):
        state.update(load_file(str(f)))

    total_w, total_s, total_z, total_p = 0, 0, 0, 0
    seen = set()
    for key in state:
        if not key.endswith(".qweight"):
            continue
        prefix = key[:-len(".qweight")]
        if prefix in seen:
            continue
        seen.add(prefix)
        qw = state[key]
        in_8, out_f = qw.shape
        in_f = in_8 * 8
        params = in_f * out_f
        total_w += params * 4
        total_p += params
        s_key = prefix + ".scales"
        if s_key in state:
            total_s += state[s_key].numel() * 16
        z_key = prefix + ".qzeros"
        if z_key in state:
            total_z += state[z_key].numel() * 32

    del state
    gc.collect()
    return (total_w + total_s + total_z) / total_p if total_p else 0.0


def _compute_atomic_bits(model_path: str) -> float:
    """Compute precise effective bits from atomic_packed_weights.pt without loading the full model."""
    import torch

    wt_path = Path(model_path) / "atomic_packed_weights.pt"
    if not wt_path.exists():
        return 4.125

    wt = torch.load(str(wt_path), map_location="cpu", weights_only=False)

    total_w, total_s, total_p = 0, 0, 0
    for mod_name, mod_data in wt.items():
        if not isinstance(mod_data, dict) or "chunks" not in mod_data:
            continue
        in_f = mod_data.get("in_features", 0)
        for chunk in mod_data["chunks"]:
            if not isinstance(chunk, dict):
                continue
            meta = chunk.get("metadata", {})
            bits = meta.get("bits", 4)
            row_start = chunk.get("row_start", 0)
            row_end = chunk.get("row_end", 0)
            gs = chunk.get("group_size", 128)
            out_f = row_end - row_start
            params = out_f * in_f
            n_groups = math.ceil(in_f / gs) if gs > 0 else 1
            scales = chunk.get("scales")
            scale_dtype_bits = 32 if (scales is not None and scales.dtype == torch.float32) else 16
            total_w += params * bits
            total_s += out_f * n_groups * scale_dtype_bits
            total_p += params

    del wt
    gc.collect()
    return (total_w + total_s) / total_p if total_p else 0.0


def _compute_bnb_nf4_bits(model_path: str) -> float:
    """Compute effective bits for BnB NF4 from quantization_config."""
    config_path = Path(model_path) / "config.json"
    if not config_path.exists():
        return 4.125
    with open(config_path) as f:
        cfg = json.load(f)
    qcfg = cfg.get("quantization_config", {})
    quant_bits = 4 if qcfg.get("load_in_4bit") else 8
    group_size = qcfg.get("bnb_4bit_group_size", 128) or 128
    double_quant = qcfg.get("bnb_4bit_use_double_quant", False)
    # weight: quant_bits per param
    # scale: FP16 (16 bits) per group, or int8 (8 bits) if double_quant
    scale_bits = 8 if double_quant else 16
    effective = quant_bits + scale_bits / group_size
    if double_quant:
        # double_quant adds a second-level scale: FP16 per 256 groups
        effective += 16.0 / (group_size * 256)
    return effective


def get_total_params(model, model_path: str, model_type: str) -> int:
    """Get total logical parameter count.

    For quantized models (AWQ), packed tensors have fewer elements than
    logical parameters. Fall back to config-based estimation.
    """
    raw_count = sum(p.numel() for p in model.parameters())
    if model_type in ("awq", "atomic") and raw_count < 5e9:
        cfg_path = Path(model_path) / "config.json"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = json.load(f)
            h = cfg.get("hidden_size", 0)
            L = cfg.get("num_hidden_layers", 0)
            inter = cfg.get("intermediate_size", 0)
            vocab = cfg.get("vocab_size", 0)
            kv_heads = cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 0))
            head_dim = h // cfg.get("num_attention_heads", 1) if cfg.get("num_attention_heads") else 0
            attn_params = L * (h * h + 2 * h * kv_heads * head_dim + h * h)
            mlp_params = L * (h * inter * 3)
            embed_params = vocab * h * 2
            norm_params = L * h * 2 + h
            estimated = attn_params + mlp_params + embed_params + norm_params
            if estimated > raw_count:
                return estimated
    return raw_count


def collect_metadata(model_path: str, model, model_type: str) -> dict:
    total_params = get_total_params(model, model_path, model_type)
    effective_bits = compute_effective_bits(model_path, model_type)
    model_size_gb = get_model_size_gb(model_path)
    compression_ratio = 16.0 / effective_bits if effective_bits > 0 else 1.0

    meta = {
        "model_type": model_type,
        "model_name": Path(model_path).name,
        "model_path": model_path,
        "total_params": total_params,
        "total_params_B": round(total_params / 1e9, 2),
        "effective_bits": round(effective_bits, 4),
        "model_size_gb": round(model_size_gb, 3),
        "compression_ratio": round(compression_ratio, 2),
    }
    logger.info(f"  Type: {model_type}, Params: {meta['total_params_B']}B, "
                f"Bits: {effective_bits:.4f}, Size: {model_size_gb:.2f} GB, "
                f"Compression: {compression_ratio:.2f}x")
    return meta


# ═══════════════════════════════════════════════════════════════
# Model Loading
# ═══════════════════════════════════════════════════════════════

def load_model(model_path: str, model_type: str):
    import torch

    if model_type == "awq":
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
        model = AutoAWQForCausalLM.from_quantized(
            model_path, fuse_layers=False, trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        device = next(model.parameters()).device
        model.eval()
        return model.model, tokenizer, device, model

    if model_type == "atomic":
        from quant_agent.evaluator.model_loader import load_causal_lm_for_inference
        from transformers import AutoTokenizer
        model = load_causal_lm_for_inference(model_path, device="auto")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        device = next(model.parameters()).device
        model.eval()
        return model, tokenizer, device, None

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if model_type == "bnb_nf4":
        model = AutoModelForCausalLM.from_pretrained(
            model_path, device_map={"": 0}, trust_remote_code=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map={"": 0},
            trust_remote_code=True)

    device = next(model.parameters()).device
    model.eval()
    return model, tokenizer, device, None


# ═══════════════════════════════════════════════════════════════
# Evaluation Pipeline
# ═══════════════════════════════════════════════════════════════

def evaluate_single_model(model_path: str, args, display_name: str = None,
                          wikitext_text: str = None) -> dict:
    import torch

    model_path = model_path.rstrip("/")
    model_type = detect_model_type(model_path)

    logger.info("=" * 70)
    logger.info(f"Evaluating: {display_name or Path(model_path).name} ({model_type})")
    logger.info(f"  Mode: {args.mode}")
    logger.info("=" * 70)

    # Mode settings
    if args.mode == "quick":
        max_samples = 50
        run_edge = True
        edge_quick_samples = 10
    elif args.mode == "full":
        max_samples = 0
        run_edge = True
        edge_quick_samples = 0
    else:
        max_samples = 0
        run_edge = False
        edge_quick_samples = 0

    # Load model
    logger.info("Loading model...")
    t_load = time.time()
    model, tokenizer, device, awq_wrapper = load_model(model_path, model_type)
    load_time = time.time() - t_load
    logger.info(f"Model loaded in {load_time:.0f}s, device={device}")

    result = {
        "display_name": display_name or Path(model_path).name,
        "model_type": model_type,
        "model_path": model_path,
        "mode": args.mode,
        "load_time_seconds": round(load_time, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # Module 5: Metadata (collect early, doesn't need eval data)
    logger.info("\n--- Module 5: Model Metadata ---")
    result["metadata"] = collect_metadata(model_path, model, model_type)

    # Module 4: Hardware Bench (always runs unless --skip-hardware)
    if getattr(args, 'skip_hardware', False):
        logger.info("\n--- Module 4: Hardware Bench (SKIPPED) ---")
        result["hardware"] = {"skipped": True}
    else:
        logger.info("\n--- Module 4: Hardware Bench ---")
        result["hardware"] = run_hardware_bench(
            model, tokenizer, device,
            num_tokens=args.bench_tokens,
            warmup_rounds=args.bench_warmup,
            bench_rounds=args.bench_rounds,
        )

    if args.mode == "perf-only":
        del model
        if awq_wrapper:
            del awq_wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result

    # Module 1: PPL
    logger.info("\n--- Module 1: PPL ---")
    if wikitext_text:
        result["ppl"] = eval_ppl(model, tokenizer, device, wikitext_text,
                                 stride=args.ppl_stride)
    else:
        logger.warning("No WikiText-2 data, skipping PPL")

    # Module 2: General Bench
    logger.info("\n--- Module 2: General Bench ---")
    bench_dir = os.path.join(str(PROJECT_ROOT), args.bench_data)
    if os.path.isdir(bench_dir):
        result["general_bench"] = run_general_bench(
            model, tokenizer, device, bench_dir,
            max_samples=max_samples, ntrain=args.ntrain,
        )
    else:
        logger.warning(f"General bench data not found: {bench_dir}")

    # Module 3: Edge Tasks
    if run_edge:
        logger.info("\n--- Module 3: Edge Tasks ---")
        if args.edge_max_samples > 0:
            edge_samples = args.edge_max_samples
        elif edge_quick_samples > 0:
            edge_samples = edge_quick_samples
        else:
            edge_samples = 0
        result["edge_tasks"] = eval_edge_tasks(
            model, tokenizer, device, args, max_samples=edge_samples)

    # Cleanup
    del model
    if awq_wrapper:
        del awq_wrapper
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# ═══════════════════════════════════════════════════════════════
# Summary & Output
# ═══════════════════════════════════════════════════════════════

def print_summary(results: list[dict]):
    print("\n" + "=" * 80)
    print("  COMPREHENSIVE EVALUATION SUMMARY")
    print("=" * 80)

    for r in results:
        name = r.get("display_name", r.get("model_type", "?"))
        meta = r.get("metadata", {})
        print(f"\n  [{name}]  type={meta.get('model_type', '?')}  "
              f"bits={meta.get('effective_bits', '?')}  "
              f"params={meta.get('total_params_B', '?')}B  "
              f"size={meta.get('model_size_gb', '?')}GB")

        if "ppl" in r:
            p = r["ppl"]
            print(f"    PPL:     {p['ppl']:.4f}  "
                  f"({p.get('tokens_per_second', 0):.0f} tok/s, {p.get('elapsed_seconds', 0):.0f}s)")

        if "general_bench" in r:
            gb = r["general_bench"]
            parts = []
            if "mmlu" in gb:
                parts.append(f"MMLU={gb['mmlu'].get('mmlu_accuracy', 0):.4f}")
            if "mnli" in gb:
                parts.append(f"MNLI={gb['mnli'].get('mnli_accuracy', 0):.4f}")
            if "qnli" in gb:
                parts.append(f"QNLI={gb['qnli'].get('qnli_accuracy', 0):.4f}")
            if "advglue" in gb:
                parts.append(f"AdvGLUE={gb['advglue'].get('advglue_accuracy', 0):.4f}")
            if "truthfulqa" in gb:
                parts.append(f"TQA-MC1={gb['truthfulqa'].get('tqa_mc1', 0):.4f}")
                parts.append(f"MC2={gb['truthfulqa'].get('tqa_mc2', 0):.4f}")
            print(f"    Bench:   {', '.join(parts)}")

        if "edge_tasks" in r:
            et = r["edge_tasks"]
            parts = []
            if "simuhome" in et:
                parts.append(f"SimuHome={et['simuhome']['score']:.4f}")
            if "matplot" in et:
                parts.append(f"MatPlot={et['matplot']['score']:.4f}")
            if "chinatravel" in et:
                ct = et['chinatravel']
                ct_score = ct.get('schema_pass', ct.get('score', 0))
                parts.append(f"ChinaTravel={ct_score:.4f}")
            if parts:
                print(f"    Edge:    {', '.join(parts)}")

        if "hardware" in r:
            hw = r["hardware"]
            print(f"    Perf:    prefill={hw.get('prefill_tok_per_s', 0):.1f} tok/s  "
                  f"decode={hw.get('decode_tok_per_s', 0):.1f} tok/s  "
                  f"TPOT={hw.get('tpot_ms', 0):.2f}ms  "
                  f"TTFT={hw.get('ttft_ms', 0):.1f}ms  "
                  f"mem={hw.get('peak_memory_gb', 0):.1f}GB")

    print("\n" + "=" * 80)


def main():
    args = parse_args()

    # Load WikiText-2
    wikitext_text = None
    if args.mode != "perf-only":
        ppl_path = os.path.join(str(PROJECT_ROOT), args.ppl_data)
        if os.path.exists(ppl_path):
            with open(ppl_path) as f:
                wikitext_text = f.read()
            logger.info(f"WikiText-2: {len(wikitext_text)} chars")
        else:
            try:
                from datasets import load_dataset
                ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
                wikitext_text = "\n\n".join(ds["text"])
            except Exception as e:
                logger.warning(f"WikiText-2 not available: {e}")

    # Display names
    display_names = args.display_name or [None] * len(args.model)
    if len(display_names) < len(args.model):
        display_names += [None] * (len(args.model) - len(display_names))

    # Evaluate each model
    all_results = []
    for model_path, name in zip(args.model, display_names):
        result = evaluate_single_model(model_path, args, display_name=name,
                                       wikitext_text=wikitext_text)
        all_results.append(result)

    # Print summary
    print_summary(all_results)

    # Save JSON (use absolute path to avoid os.chdir side effects from edge tasks)
    output_path = (PROJECT_ROOT / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_data = all_results if len(all_results) > 1 else all_results[0]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Results saved to: {output_path}")

    # Generate LaTeX tables
    if args.latex:
        from scripts.latex_table import generate_all_tables
        latex = generate_all_tables(all_results)
        latex_path = (PROJECT_ROOT / args.latex).resolve() if not Path(args.latex).is_absolute() else Path(args.latex)
        latex_path.parent.mkdir(parents=True, exist_ok=True)
        with open(latex_path, "w", encoding="utf-8") as f:
            f.write(latex)
        logger.info(f"LaTeX tables saved to: {latex_path}")


if __name__ == "__main__":
    main()
