#!/bin/bash
# EfficientQAT vs Agent QAT 对比实验
# 模型: Llama-3.1-8B-Instruct (HF格式, EfficientQAT兼容)
# 对比: 峰值内存、PPL、可适应能力
set -u

MAOSW=/home/wangsf/maosw
RES=$MAOSW/quant_agent/results/qwen3_8b/efficientqat_cmp
mkdir -p $RES

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# ============================================================
# Part 1: EfficientQAT Block-AP (全参数QAT)
# ============================================================
log "=== Part 1: EfficientQAT Block-AP ==="

EQAT_PY=/home/wangsf/.conda/envs/bl_eqat/bin/python
export HF_ENDPOINT=https://hf-mirror.com

MODEL=$MAOSW/used/model/llama3.1_8b_instruct
cd $MAOSW/EfficientQAT

# Block-AP: w4g128 (4-bit, group=128)
log "Block-AP training (w4g128)..."
CUDA_VISIBLE_DEVICES=0 $EQAT_PY main_block_ap.py \
    --model "$MODEL" \
    --output_dir ./output/block_ap_log/llama31-8b-w4g128 \
    --net Llama-3 \
    --wbits 4 \
    --group_size 128 \
    --quant_lr 1e-4 \
    --weight_lr 1e-5 \
    --real_quant \
    --eval_ppl \
    --train_size 2000 \
    --save_quant_dir ./output/block_ap_models/llama31-8b-w4g128 \
    2>&1 | tee $RES/eqat_block_ap.log

log "Block-AP done"

# 评测 EfficientQAT PPL
log "Evaluating EfficientQAT PPL..."
cd $MAOSW/quant_agent
QA_PY=/home/wangsf/.conda/envs/quant_agent/bin/python

# EfficientQAT保存的模型格式是自定义的，用它自己的eval来测PPL
cd $MAOSW/EfficientQAT
CUDA_VISIBLE_DEVICES=0 $EQAT_PY main_block_ap.py \
    --resume_quant ./output/block_ap_models/llama31-8b-w4g128 \
    --net Llama-3 \
    --wbits 4 \
    --group_size 128 \
    --output_dir $RES/eqat_eval_out \
    --eval_ppl \
    2>&1 | tee $RES/eqat_eval.log

log "EfficientQAT eval done"

# ============================================================
# Part 2: Our WSQ+Rot+VQ+QAT (LoRA-based QAT)
# ============================================================
log "=== Part 2: Our LoRA-QAT ==="

cd $MAOSW/quant_agent

# 使用相同模型 Llama-3.1-8B, 相同 4-bit, 相同训练数据(wikitext2 2000 samples)
$QA_PY scripts/run_wsq_qat.py \
    --model "$MODEL" \
    --bits 4 \
    --rot-vq \
    --vq-dim 4 \
    --stages general \
    --general-samples 2000 \
    --epochs 1.0 \
    --max-seq-len 2048 \
    --save-merged $MAOSW/used/model/llama31_8b_wsq4_rotvq4_qat_merged \
    --result-file $RES/our_qat_ppl.json \
    2>&1 | tee $RES/our_qat.log

log "Our QAT training done"

# 重量化
$QA_PY scripts/make_wsq_rot_vq_fakequant.py \
    --model $MAOSW/used/model/llama31_8b_wsq4_rotvq4_qat_merged \
    --bits 4 --vq-dim 4 \
    --output-dir $MAOSW/used/model/llama31_8b_wsq4_rotvq4_qat_fq \
    2>&1 | tee $RES/our_requant.log

log "Our requant done"

# PPL评测
$QA_PY scripts/eval_ppl_only.py \
    --model $MAOSW/used/model/llama31_8b_wsq4_rotvq4_qat_fq \
    --output $RES/our_ppl.json \
    2>&1 | tee $RES/our_eval.log

log "Our eval done"

# ============================================================
# Part 3: 汇总结果
# ============================================================
log "=== Part 3: Summarizing ==="
$QA_PY -c "
import re, json, os

RES = '$RES'
results = {}

# EfficientQAT peak memory from log
try:
    with open(os.path.join(RES, 'eqat_block_ap.log')) as f:
        text = f.read()
    # look for memory mentions
    max_mem = 0
    for m in re.finditer(r'(\d+\.?\d*)\s*(GiB|GB|MiB)', text):
        val, unit = m.groups()
        val = float(val)
        if 'MiB' in unit: val /= 1024
        max_mem = max(max_mem, val)
    results['eqat_peak_mem_gb'] = round(max_mem, 2)
    # Extract PPL
    ppl_match = re.search(r'wikitext.*?PPL[:\s]+([\d.]+)', text, re.IGNORECASE)
    if ppl_match:
        results['eqat_ppl'] = float(ppl_match.group(1))
except Exception as e:
    results['eqat_error'] = str(e)

# Our QAT peak memory from log
try:
    with open(os.path.join(RES, 'our_qat.log')) as f:
        text = f.read()
    max_mem = 0
    for m in re.finditer(r'(\d+\.?\d*)\s*(GiB|GB|MiB)', text):
        val, unit = m.groups()
        val = float(val)
        if 'MiB' in unit: val /= 1024
        max_mem = max(max_mem, val)
    results['our_peak_mem_gb'] = round(max_mem, 2)
except Exception as e:
    results['our_error'] = str(e)

# Our PPL from json
try:
    with open(os.path.join(RES, 'our_ppl.json')) as f:
        ppl_data = json.load(f)
    results['our_ppl'] = ppl_data.get('ppl') or ppl_data.get('wikitext2_ppl')
except: pass

# Also check ppl json
try:
    with open(os.path.join(RES, 'our_qat_ppl.json')) as f:
        ppl_data = json.load(f)
    if 'ppl' not in results:
        results['our_ppl'] = ppl_data.get('ppl') or ppl_data.get('wikitext2_ppl')
except: pass

# EfficientQAT eval log for PPL
try:
    with open(os.path.join(RES, 'eqat_eval.log')) as f:
        text = f.read()
    ppl_match = re.search(r'wikitext.*?PPL[:\s]+([\d.]+)', text, re.IGNORECASE)
    if ppl_match and 'eqat_ppl' not in results:
        results['eqat_ppl'] = float(ppl_match.group(1))
except: pass

json.dump(results, open(os.path.join(RES, 'summary.json'), 'w'), indent=2)
print(json.dumps(results, indent=2))
"

log "=== ALL DONE ==="
log "Results in $RES/"
