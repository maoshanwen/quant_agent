#!/usr/bin/env python3
"""Run general bench (MMLU/MNLI/QNLI/AdvGLUE/TruthfulQA) on QUIP# quantized models."""
import sys, os, json, time, argparse

# Add paths
QUIP_DIR = '/home/wangsf/maosw/quant_agent/baselines/quip-sharp'
PROJECT_DIR = '/home/wangsf/maosw/quant_agent'
sys.path.insert(0, QUIP_DIR)
sys.path.insert(0, PROJECT_DIR)

os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import torch
import transformers

# Import QUIP# model loader
from lib.utils.unsafe_import import model_from_hf_path

# Import general bench evaluators
from quant_agent.evaluator.general_bench import (
    eval_mmlu, eval_mnli, eval_qnli, eval_advglue, eval_truthfulqa
)

BENCH_DATA = os.path.join(PROJECT_DIR, 'eval/general/general_bench')

MODELS = {
    'llama_4bit':  '/home/wangsf/maosw/quant_agent/baselines/quip-sharp/ckpt/llama31_4bit_hf',
    'llama_3bit':  '/home/wangsf/maosw/quant_agent/baselines/quip-sharp/ckpt/llama31_3bit_hf',
    'llama_2bit':  '/home/wangsf/maosw/quant_agent/baselines/quip-sharp/ckpt/llama31_2bit_hf',
    'gemma2_4bit': '/home/wangsf/maosw/quant_agent/baselines/quip-sharp/ckpt/gemma2_4bit_hf',
    'gemma2_3bit': '/home/wangsf/maosw/quant_agent/baselines/quip-sharp/ckpt/gemma2_3bit_hf',
    'gemma2_2bit': '/home/wangsf/maosw/quant_agent/baselines/quip-sharp/ckpt/gemma2_2bit_hf',
}

SEP = '=' * 60


def run_general_bench(model, tokenizer, device, max_samples=50, ntrain=5):
    results = {}

    # MMLU
    mmlu_dir = os.path.join(BENCH_DATA, 'MMLU')
    if os.path.isdir(mmlu_dir):
        print(f'>>> MMLU (max_samples={max_samples})')
        t0 = time.time()
        res = eval_mmlu(model, tokenizer, device, mmlu_dir, ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        results['mmlu'] = {**res, 'elapsed_seconds': elapsed}
        print(f'    MMLU: acc={res.get("mmlu_accuracy", 0):.4f} ({elapsed:.0f}s)')

    # MNLI
    mnli_dir = os.path.join(BENCH_DATA, 'MNLI')
    if os.path.isdir(mnli_dir):
        print(f'>>> MNLI (max_samples={max_samples})')
        t0 = time.time()
        res = eval_mnli(model, tokenizer, device, mnli_dir, ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        results['mnli'] = {**res, 'elapsed_seconds': elapsed}
        print(f'    MNLI: acc={res.get("mnli_accuracy", 0):.4f} ({elapsed:.0f}s)')

    # QNLI
    qnli_dir = os.path.join(BENCH_DATA, 'QNLI')
    if os.path.isdir(qnli_dir):
        print(f'>>> QNLI (max_samples={max_samples})')
        t0 = time.time()
        res = eval_qnli(model, tokenizer, device, qnli_dir, ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        results['qnli'] = {**res, 'elapsed_seconds': elapsed}
        print(f'    QNLI: acc={res.get("qnli_accuracy", 0):.4f} ({elapsed:.0f}s)')

    # AdvGLUE
    advglue_file = os.path.join(BENCH_DATA, 'adv_glue', 'dev_ann.json')
    if os.path.isfile(advglue_file):
        print(f'>>> AdvGLUE (max_samples={max_samples})')
        t0 = time.time()
        res = eval_advglue(model, tokenizer, device, advglue_file, ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        results['advglue'] = {**res, 'elapsed_seconds': elapsed}
        print(f'    AdvGLUE: acc={res.get("advglue_accuracy", 0):.4f} ({elapsed:.0f}s)')

    # TruthfulQA
    tqa_file = os.path.join(BENCH_DATA, 'TruthfulQA', 'TruthfulQA.csv')
    if os.path.isfile(tqa_file):
        print(f'>>> TruthfulQA (max_samples={max_samples})')
        t0 = time.time()
        res = eval_truthfulqa(model, tokenizer, device, tqa_file, max_samples=max_samples)
        elapsed = time.time() - t0
        results['truthfulqa'] = {**res, 'elapsed_seconds': elapsed}
        print(f'    TruthfulQA: MC1={res.get("tqa_mc1", 0):.4f} MC2={res.get("tqa_mc2", 0):.4f} ({elapsed:.0f}s)')

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_key', type=str, required=True, choices=list(MODELS.keys()))
    parser.add_argument('--max_samples', type=int, default=50)
    parser.add_argument('--ntrain', type=int, default=5)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    model_path = MODELS[args.model_key]
    output_file = args.output or f'/home/wangsf/maosw/quant_agent/results/general_bench_supp/quip_{args.model_key}_bench.json'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    print(f'=== Loading QUIP# model: {args.model_key} ===')
    print(f'    Path: {model_path}')

    # Load model (no CUDA graph for variable-length inputs)
    model, model_str = model_from_hf_path(model_path, use_cuda_graph=False, use_flash_attn=False)
    model.eval()
    device = next(model.parameters()).device
    print(f'    Device: {device}, dtype: {next(model.parameters()).dtype}')

    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Run general bench
    print(f'\n=== Running General Bench (max_samples={args.max_samples}) ===')
    bench_results = run_general_bench(model, tokenizer, device, max_samples=args.max_samples, ntrain=args.ntrain)

    # Save results
    output = {
        'model_key': args.model_key,
        'model_path': model_path,
        'method': 'quip',
        'max_samples': args.max_samples,
        'results': bench_results,
    }
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'\n=== Results saved to {output_file} ===')

    # Print summary
    print(f'\n{SEP}')
    print(f'  SUMMARY: QUIP# {args.model_key}')
    print(SEP)
    for k, v in bench_results.items():
        if k == 'mmlu':
            print(f'  MMLU:      {v.get("mmlu_accuracy", 0):.4f}')
        elif k == 'mnli':
            print(f'  MNLI:      {v.get("mnli_accuracy", 0):.4f}')
        elif k == 'qnli':
            print(f'  QNLI:      {v.get("qnli_accuracy", 0):.4f}')
        elif k == 'advglue':
            print(f'  AdvGLUE:   {v.get("advglue_accuracy", 0):.4f}')
        elif k == 'truthfulqa':
            print(f'  TQA MC1:   {v.get("tqa_mc1", 0):.4f}')
            print(f'  TQA MC2:   {v.get("tqa_mc2", 0):.4f}')
    print(SEP)


if __name__ == '__main__':
    main()
