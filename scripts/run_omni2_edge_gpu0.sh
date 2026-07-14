#!/bin/bash
# Parallel OmniQuant 2bit edge on GPU0 (isolated config/results_gpu0), concurrent
# with the GPU1 sequential run. Copies results to results/edge_omni2.
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified_gpu0.yaml
M=/home/wangsf/maosw/used/model/qwen3_14B_omni_2bit
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [omni2-edge-gpu0] $*"; }

log "=== OmniQuant 2bit stratified edge (GPU0, parallel) ==="
rm -f eval/edge_task/results_gpu0/*.json 2>/dev/null
$PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" && {
    mkdir -p results/edge_omni2; cp eval/edge_task/results_gpu0/*.json results/edge_omni2/;
    log "omni2 edge OK -> results/edge_omni2/"; } \
    || log "omni2 edge FAIL"
log "=== OMNI2 EDGE (GPU0) DONE ==="
