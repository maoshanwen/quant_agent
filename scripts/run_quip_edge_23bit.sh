#!/bin/bash
# QuIP# 2-bit and 3-bit stratified edge eval — uses bl_quip conda env.
# Runs on n2 (GPU0) while n1 runs WSQ 2-bit d=8 edge eval.
# Usage: run_quip_edge_23bit.sh [gpu]
set -u
cd /home/wangsf/maosw/quant_agent
PY=/home/wangsf/.conda/envs/bl_quip/bin/python
export CUDA_HOME= PATH=/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin TORCH_CUDA_ARCH_LIST=8.0
export CUDA_VISIBLE_DEVICES=${1:-0}
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:/home/wangsf/maosw/quant_agent/baselines/quip-sharp:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified.yaml
TMP=eval/edge_task/results_quip
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [quip-edge-23] $*"; }

for BITS in 3 2; do
  M=/home/wangsf/maosw/quant_agent/baselines/quip-sharp/ckpt/qwen3_${BITS}bit_pad
  OUT=results/edge_quip${BITS}
  log "=== QuIP# ${BITS}bit stratified edge (model=$M, gpu=${1:-0}) ==="
  rm -f "$TMP"/*.json 2>/dev/null
  $PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" --output-dir "$TMP" && {
      mkdir -p "$OUT"; cp "$TMP"/*.json "$OUT"/;
      log "quip${BITS} edge OK -> $OUT/"; } \
      || log "quip${BITS} edge FAIL"
done
log "=== ALL QUIP 2/3BIT EDGE DONE ==="
