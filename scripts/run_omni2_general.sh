#!/bin/bash
# OmniQuant 2bit general eval (PPL + MMLU + NLI + advGLUE + TruthfulQA).
# Mirrors scripts/run_awq_eval.sh methodology; pinned to GPU0.
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=0
M=/home/wangsf/maosw/used/model/qwen3_14B_omni_2bit
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"   # edge done separately
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [omni2-gen] $*"; }

log "=== OmniQuant 2bit general eval (GPU0) ==="
$PY scripts/run_comprehensive_eval.py --model "$M" --mode full $NE \
    --display-name qwen3_14B_omni2 --output results/omni2_full_eval.json \
    && log "omni2 general OK -> results/omni2_full_eval.json" || log "omni2 general FAIL"
log "=== OMNI2 GENERAL DONE ==="
