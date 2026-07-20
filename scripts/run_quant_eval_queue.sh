#!/bin/bash
# Sequential GPU eval queue for quantized models (runs after FP16 re-eval frees GPU).
# General bench via run_comprehensive_eval (edge skipped); edge via stratified runner.
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python

WSQ=/home/wangsf/maosw/used/model/qwen3_14B_atomic_nf4_full
AWQ=/home/wangsf/maosw/used/model/qwen3_14B_awq_w4g128
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"   # skip edge in comprehensive
CFG=eval/edge_task/config_stratified.yaml
FP16_PID="${1:-}"

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# 0. preserve FP16 stratified edge results before they get overwritten
mkdir -p results/edge_fp16
cp eval/edge_task/results/*.json results/edge_fp16/ 2>/dev/null && log "backed up FP16 edge -> results/edge_fp16/"

# 1. wait for FP16 re-eval (A) to release the GPU
if [ -n "$FP16_PID" ]; then
  log "waiting for FP16 re-eval PID=$FP16_PID ..."
  while kill -0 "$FP16_PID" 2>/dev/null; do sleep 60; done
  log "FP16 re-eval finished; GPU free"
fi

# 2. WSQ general (PPL + MMLU + NLI + advGLUE + TruthfulQA)
log "=== WSQ general eval ==="
$PY scripts/run_comprehensive_eval.py --model "$WSQ" --mode full $NE \
    --display-name qwen3_14B_wsq --output results/wsq_full_eval.json && log "WSQ general OK" || log "WSQ general FAIL"

# 3. AWQ general
log "=== AWQ general eval ==="
$PY scripts/run_comprehensive_eval.py --model "$AWQ" --mode full $NE \
    --display-name qwen3_14B_awq --output results/awq_full_eval.json && log "AWQ general OK" || log "AWQ general FAIL"

# 4. WSQ stratified edge (matplot/chinatravel/simuhome, L1-L4)
log "=== WSQ stratified edge ==="
$PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$WSQ" && {
    mkdir -p results/edge_wsq; cp eval/edge_task/results/*.json results/edge_wsq/; log "WSQ edge OK -> results/edge_wsq/"; } || log "WSQ edge FAIL"

# 5. AWQ stratified edge
log "=== AWQ stratified edge ==="
$PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$AWQ" && {
    mkdir -p results/edge_awq; cp eval/edge_task/results/*.json results/edge_awq/; log "AWQ edge OK -> results/edge_awq/"; } || log "AWQ edge FAIL"

log "=== QUEUE ALL DONE ==="
