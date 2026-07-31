#!/usr/bin/env python3
"""Re-run OmniQuant quantization (resume saved params), then run general bench."""
import sys, os, json, time, argparse

PROJECT_DIR = '/home/wangsf/maosw/quant_agent'
OMNI_DIR = '/home/wangsf/maosw/quant_agent/baselines/OmniQuant'
sys.path.insert(0, PROJECT_DIR)
sys.path.insert(0, OMNI_DIR)

os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

import torch
import numpy as np
import random

# OmniQuant imports
from models.LMClass import LMClass
from quantize.omniquant import omniquant
from quantize.int_linear import QuantLinear
from models.int_llama_layer import QuantLlamaDecoderLayer
from models.int_gemma2_layer import QuantGemma2DecoderLayer
from datautils import get_loaders
import utils
from pathlib import Path

# General bench imports
from quant_agent.evaluator.general_bench import (
    eval_mmlu, eval_mnli, eval_qnli, eval_advglue, eval_truthfulqa
)

BENCH_DATA = os.path.join(PROJECT_DIR, 'eval/general/general_bench')

MODEL_CONFIGS = {
    'llama_4bit': {
        'model': '/home/wangsf/maosw/used/model/llama3.1_8b_instruct',
        'net': 'llama3.1-8b', 'wbits': 4,
        'resume': os.path.join(OMNI_DIR, 'log/llama_omni_4bit_v2/omni_parameters.pth'),
    },
    'llama_3bit': {
        'model': '/home/wangsf/maosw/used/model/llama3.1_8b_instruct',
        'net': 'llama3.1-8b', 'wbits': 3,
        'resume': os.path.join(OMNI_DIR, 'log/llama_omni_3bit_v2/omni_parameters.pth'),
    },
    'llama_2bit': {
        'model': '/home/wangsf/maosw/used/model/llama3.1_8b_instruct',
        'net': 'llama3.1-8b', 'wbits': 2,
        'resume': os.path.join(OMNI_DIR, 'log/llama_omni_2bit_v2/omni_parameters.pth'),
    },
    'gemma2_4bit': {
        'model': '/home/wangsf/maosw/used/model/gemma2_9B',
        'net': 'gemma2-9b', 'wbits': 4,
        'resume': os.path.join(OMNI_DIR, 'log/gemma2_omni_4bit/omni_parameters.pth'),
    },
    'gemma2_3bit': {
        'model': '/home/wangsf/maosw/used/model/gemma2_9B',
        'net': 'gemma2-9b', 'wbits': 3,
        'resume': os.path.join(OMNI_DIR, 'log/gemma2_omni_3bit/omni_parameters.pth'),
    },
    'gemma2_2bit': {
        'model': '/home/wangsf/maosw/used/model/gemma2_9B',
        'net': 'gemma2-9b', 'wbits': 2,
        'resume': os.path.join(OMNI_DIR, 'log/gemma2_omni_2bit/omni_parameters.pth'),
    },
}

SEP = '=' * 60


class Args:
    """Simulate argparse args for OmniQuant."""
    def __init__(self, cfg):
        self.model = cfg['model']
        self.net = cfg['net']
        self.wbits = cfg['wbits']
        self.resume = cfg.get('resume')
        self.cache_dir = './cache'
        self.output_dir = './log/omni_bench_tmp'
        self.save_dir = None
        self.real_quant = False
        self.calib_dataset = 'wikitext2'
        self.nsamples = 128
        self.batch_size = 1
        self.seed = 2
        self.tasks = ''
        self.eval_ppl = False
        self.num_fewshot = 0
        self.abits = 16
        self.group_size = None
        self.alpha = 0.5
        self.let_lr = 5e-3
        self.lwc_lr = 1e-2
        self.wd = 0
        self.epochs = 0  # Skip optimization when resuming
        self.let = False
        self.lwc = True
        self.aug_loss = False
        self.symmetric = False
        self.disable_zero_point = False
        self.a_dynamic_method = 'per_token'
        self.w_dynamic_method = 'per_channel'
        self.limit = -1
        self.multigpu = False
        self.deactive_amp = False
        self.attn_implementation = 'eager'
        self.act_scales = None
        self.act_shifts = None
        self.model_family = self.net.split('-')[0]


def run_general_bench(model, tokenizer, device, max_samples=50, ntrain=5):
    results = {}

    for name, fn, data_path in [
        ('mmlu', eval_mmlu, os.path.join(BENCH_DATA, 'MMLU')),
        ('mnli', eval_mnli, os.path.join(BENCH_DATA, 'MNLI')),
        ('qnli', eval_qnli, os.path.join(BENCH_DATA, 'QNLI')),
    ]:
        if not os.path.isdir(data_path):
            print(f'  {name.upper()} data not found: {data_path}')
            continue
        print(f'>>> {name.upper()} (max_samples={max_samples})')
        t0 = time.time()
        res = fn(model, tokenizer, device, data_path, ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        results[name] = {**res, 'elapsed_seconds': elapsed}
        acc_key = f'{name}_accuracy'
        print(f'    {name.upper()}: acc={res.get(acc_key, 0):.4f} ({elapsed:.0f}s)')

    advglue_file = os.path.join(BENCH_DATA, 'adv_glue', 'dev_ann.json')
    if os.path.isfile(advglue_file):
        print(f'>>> AdvGLUE (max_samples={max_samples})')
        t0 = time.time()
        res = eval_advglue(model, tokenizer, device, advglue_file, ntrain=ntrain, max_samples=max_samples)
        elapsed = time.time() - t0
        results['advglue'] = {**res, 'elapsed_seconds': elapsed}
        print(f'    AdvGLUE: acc={res.get("advglue_accuracy", 0):.4f} ({elapsed:.0f}s)')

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
    parser.add_argument('--model_key', type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument('--max_samples', type=int, default=50)
    parser.add_argument('--ntrain', type=int, default=5)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model_key]
    output_file = args.output or f'/home/wangsf/maosw/quant_agent/results/general_bench_supp/omni_{args.model_key}_bench.json'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # Setup OmniQuant args
    omni_args = Args(cfg)
    random.seed(omni_args.seed)
    np.random.seed(omni_args.seed)
    torch.manual_seed(omni_args.seed)
    torch.cuda.manual_seed(omni_args.seed)

    # Quantization params
    omni_args.weight_quant_params = {
        'n_bits': omni_args.wbits,
        'per_channel_axes': [0],
        'symmetric': omni_args.symmetric,
        'dynamic_method': omni_args.w_dynamic_method,
        'group_size': omni_args.group_size,
        'lwc': omni_args.lwc,
        'disable_zero_point': omni_args.disable_zero_point,
    }
    omni_args.act_quant_params = {
        'n_bits': omni_args.abits,
        'per_channel_axes': [],
        'symmetric': False,
        'dynamic_method': omni_args.a_dynamic_method,
    }
    omni_args.q_quant_params = dict(omni_args.act_quant_params)
    omni_args.k_quant_params = dict(omni_args.act_quant_params)
    omni_args.v_quant_params = dict(omni_args.act_quant_params)
    omni_args.p_quant_params = {'n_bits': 16, 'metric': 'fix0to1'}

    omni_args.act_scales = f'./act_scales/{omni_args.net}.pt'
    omni_args.act_shifts = f'./act_shifts/{omni_args.net}.pt'

    # Create output dir
    Path(omni_args.output_dir).mkdir(parents=True, exist_ok=True)
    logger = utils.create_logger(Path(omni_args.output_dir))
    logger.info(f'Args: {omni_args}')

    # Load model
    print(f'=== Loading model: {cfg["model"]} ===')
    lm = LMClass(omni_args)
    lm.seqlen = 2048
    lm.model.eval()
    for param in lm.model.parameters():
        param.requires_grad = False

    # Load calibration data
    cache_dataloader = f'{omni_args.cache_dir}/dataloader_{omni_args.model_family}_{omni_args.calib_dataset}_{omni_args.nsamples}.cache'
    if os.path.exists(cache_dataloader):
        dataloader = torch.load(cache_dataloader)
        logger.info(f'load calibration from {cache_dataloader}')
    else:
        dataloader, _ = get_loaders(
            omni_args.calib_dataset, nsamples=omni_args.nsamples,
            seed=omni_args.seed, model=omni_args.model, seqlen=lm.seqlen)
        torch.save(dataloader, cache_dataloader)

    # Run quantization (with resume to load saved parameters, epochs=0 to skip optimization)
    print(f'=== Running OmniQuant quantization (resume={omni_args.resume}) ===')
    omniquant(lm, omni_args, dataloader, None, None, logger)

    # Move model to single GPU for eval
    lm.model = lm.model.to(lm.device)

    # Disable KV cache to avoid DynamicCache compatibility issues with int_*_layer.py
    lm.model.config.use_cache = False

    # Run general bench
    device = lm.device
    model = lm.model
    tokenizer = lm.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f'\n=== Running General Bench (max_samples={args.max_samples}) ===')
    bench_results = run_general_bench(model, tokenizer, device, max_samples=args.max_samples, ntrain=args.ntrain)

    # Save results
    output = {
        'model_key': args.model_key,
        'model_path': cfg['model'],
        'method': 'omniquant',
        'wbits': cfg['wbits'],
        'max_samples': args.max_samples,
        'results': bench_results,
    }
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'\n=== Results saved to {output_file} ===')

    # Print summary
    print(f'\n{SEP}')
    print(f'  SUMMARY: OmniQuant {args.model_key}')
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
