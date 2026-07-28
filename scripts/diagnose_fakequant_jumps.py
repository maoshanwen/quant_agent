#!/usr/bin/env python3
"""全栈分轮递进式诊断-修复实验 — 论文 §5.2 实验一.

四轮递进设计（每轮叠加一个全栈组件）:
  Round 0: 纯 WSQ2（初始）          PPL 676159
  Round 1: +旋转（Hadamard）         PPL 39049
  Round 2: +VQ(d=4, E8 格点码本)     PPL 52.16
  Round 3: +QAT(d=8, 端到端补偿)     PPL 8.970

对每轮的 fakequant 模型独立跑 LifecycleTracer + JumpDetector,
获取跳变层数和跳变神经元数, 验证"每轮修复逐层消除跳变"的闭环逻辑.
PPL 数据来自 paper_wsq 附录 E 消融表 E1.

四个模型均为标准 HF FP16 目录（fakequant 权重已注入）:
  Round 0: make_wsq_rot_fakequant.py --no-rotate --bits 2 --output-dir ...
  Round 1: make_wsq_rot_fakequant.py --bits 2 --output-dir ...
  Round 2: make_wsq_rot_vq_fakequant.py --bits 2 --vq-dim 4 --output-dir ...
  Round 3: run_wsq_qat.py（QAT 后权重吸收回量化权重）

Usage:
  python scripts/diagnose_fakequant_jumps.py \
    --fp-model  /path/to/qwen3_14B \
    --wsq-model /path/to/wsq2_norot_fq \
    --rot-model /path/to/wsq2_rot_fq \
    --rotvq-model /path/to/wsq2_rotvq_fq \
    --qat-model  /path/to/wsq2_rotvq_qat_fq \
    --output results/diagnosis_remediation/fakequant_jumps.json
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quant_agent.profiler.lifecycle_tracer import LifecycleTracer
from quant_agent.profiler.jump_detector import JumpDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("diag-fq-jumps")

# ---- 消融表 E1 的 PPL 数据（分轮）----
ROUND_INFO = [
    {"round": 0, "label": "纯 WSQ2（初始）", "ppl": 676159, "action": "—"},
    {"round": 1, "label": "+旋转", "ppl": 39049, "action": "apply_rotation"},
    {"round": 2, "label": "+VQ(d=4)", "ppl": 52.16, "action": "apply_vq"},
    {"round": 3, "label": "+QAT(d=8)", "ppl": 8.970, "action": "apply_qat"},
]

DEFAULT_CALIB = (
    "请帮我查询客厅里有哪些设备，然后把客厅的灯光亮度调到 50%，"
    "接着把卧室的空调温度设置为 26 度。"
)


def load_model(path: str, device: str = "cuda"):
    logger.info(f"Loading model: {path}")
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16, trust_remote_code=True,
    )
    model = model.to(device)
    model.eval()
    return model


def free_model(model):
    model.cpu()
    del model
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def diagnose_one(fp_snaps, quant_path, sample, device):
    """对单个 fakequant 模型跑 trace_quant + jump detect."""
    q_model = load_model(quant_path, device)
    tracer = LifecycleTracer()
    # 备份 fp 快照的原始 tensor（trace_quant 结束时会 clear_raw_tensors）
    backup = [(s._fp_activation, s._fp_key_state, s._fp_value_state) for s in fp_snaps]
    trace = tracer.trace_quant(
        q_model, sample, device=device, fp_snapshots=fp_snaps,
    )
    # 恢复，供下一轮复用
    for s, (act, key, val) in zip(fp_snaps, backup):
        s._fp_activation = act
        s._fp_key_state = key
        s._fp_value_state = val
    detector = JumpDetector(method="iqr")
    jumps = detector.detect(trace)
    n_jump_layers = len(jumps)
    n_neuron_jumps = sum(len(j.neuron_jumps) for j in jumps)
    jump_layer_ids = [j.layer_idx for j in jumps]
    free_model(q_model)
    return n_jump_layers, n_neuron_jumps, jump_layer_ids


def main():
    ap = argparse.ArgumentParser(description="全栈分轮递进诊断实验")
    ap.add_argument("--fp-model", required=True, help="原始 FP16 模型")
    ap.add_argument("--wsq-model", required=True, help="Round 0: 纯 WSQ2 fakequant")
    ap.add_argument("--rot-model", required=True, help="Round 1: WSQ2+旋转 fakequant")
    ap.add_argument("--rotvq-model", required=True, help="Round 2: WSQ2+旋转+VQ fakequant")
    ap.add_argument("--qat-model", required=True, help="Round 3: WSQ2+旋转+VQ+QAT fakequant")
    ap.add_argument("--calib-text", default=DEFAULT_CALIB, help="校准样本文本")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--output", default="results/diagnosis_remediation/fakequant_jumps.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.fp_model, trust_remote_code=True)
    sample = tokenizer(
        args.calib_text, return_tensors="pt", truncation=True, max_length=args.max_len,
    )

    quant_paths = [
        args.wsq_model,
        args.rot_model,
        args.rotvq_model,
        args.qat_model,
    ]

    # 1. 原始模型 trace_fp（获取 FP 基线快照）
    logger.info("=" * 60)
    logger.info("Step 1: 原始 FP16 模型 trace_fp")
    logger.info("=" * 60)
    fp_model = load_model(args.fp_model, device)
    tracer = LifecycleTracer()
    fp_snaps = tracer.trace_fp(fp_model, sample, device=device)
    free_model(fp_model)
    logger.info(f"trace_fp 完成: {len(fp_snaps)} 层快照已捕获")

    # 2. 逐轮 fakequant 诊断
    rounds_data = []
    for rnd, info in enumerate(ROUND_INFO):
        logger.info("=" * 60)
        logger.info(f"Step 2.{rnd}: Round {rnd} — {info['label']}")
        logger.info("=" * 60)
        n_layers, n_neurons, layer_ids = diagnose_one(
            fp_snaps, quant_paths[rnd], sample, device,
        )
        entry = {
            "round": rnd,
            "label": info["label"],
            "action": info["action"],
            "ppl": info["ppl"],
            "n_jump_layers": n_layers,
            "n_neuron_jumps": n_neurons,
            "jump_layer_ids": layer_ids,
        }
        rounds_data.append(entry)
        logger.info(
            f"Round {rnd} {info['label']}: "
            f"PPL={info['ppl']}, 跳变层={n_layers}, 跳变神经元={n_neurons}"
        )

    # 3. 保存结果
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    result = {
        "experiment": "fullstack_progressive_diagnosis",
        "model": args.fp_model,
        "calib_text": args.calib_text,
        "method": "iqr",
        "rounds": rounds_data,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info(f"结果保存到 {args.output}")

    # 4. 打印摘要表
    print("\n" + "=" * 70)
    print("全栈分轮递进诊断摘要")
    print("=" * 70)
    print(f"{'轮次':<6}{'修复措施':<22}{'PPL↓':<14}{'跳变层':<8}{'跳变神经元':<10}")
    print("-" * 70)
    for r in rounds_data:
        ppl_str = f"{r['ppl']:.3f}" if r["ppl"] < 1000 else f"{r['ppl']:.0f}"
        print(
            f"R{r['round']:<5}{r['label']:<22}{ppl_str:<14}"
            f"{r['n_jump_layers']:<8}{r['n_neuron_jumps']:<10}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
