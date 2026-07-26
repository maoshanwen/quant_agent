#!/bin/bash
# EfficientQAT Block-AP 重跑 (使用wikitext2代替redpajama)
set -u

MAOSW=/home/wangsf/maosw
RES=$MAOSW/quant_agent/results/qwen3_8b/efficientqat_cmp
mkdir -p $RES

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

EQAT_PY=/home/wangsf/.conda/envs/bl_eqat/bin/python
export HF_ENDPOINT=https://hf-mirror.com

MODEL=$MAOSW/used/model/llama3.1_8b_instruct
cd $MAOSW/EfficientQAT

# Block-AP: w4g128 with wikitext2
log "Block-AP training (w4g128, wikitext2)..."
CUDA_VISIBLE_DEVICES=0 $EQAT_PY main_block_ap.py \
    --model "$MODEL" \
    --output_dir ./output/block_ap_log/llama31-8b-w4g128-wt2 \
    --net Llama-3 \
    --wbits 4 \
    --group_size 128 \
    --quant_lr 1e-4 \
    --weight_lr 1e-5 \
    --real_quant \
    --eval_ppl \
    --calib_dataset wikitext2 \
    --train_size 2000 \
    --save_quant_dir ./output/block_ap_models/llama31-8b-w4g128 \
    2>&1 | tee $RES/eqat_block_ap2.log

log "Block-AP done. Peak memory should be in log above."

# 提取峰值内存和PPL
log "Extracting results..."
$EQAT_PY -c "
import re, json, os

RES = '$RES'
results = {}

# EfficientQAT peak memory from log
try:
    with open(os.path.join(RES, 'eqat_block_ap2.log')) as f:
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
    ppl_match = re.search(r'wikitext.*?[:\s]+([\d.]+)', text, re.IGNORECASE)
    if ppl_match:
        results['eqat_ppl'] = float(ppl_match.group(1))
except Exception as e:
    results['eqat_error'] = str(e)

json.dump(results, open(os.path.join(RES, 'eqat_summary.json'), 'w'), indent=2)
print(json.dumps(results, indent=2))
"

log "=== EfficientQAT rerun done ==="
