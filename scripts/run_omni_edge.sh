#!/bin/bash
# OmniQuant stratified edge eval (matplot/chinatravel/simuhome, L1-L4, 20/level)
# for 4/3/2 bit. SimuHome runs in offline mode (consistent with fp16/awq/paro/quip
# baselines). Pinned to GPU1. Mirrors scripts/run_awq_eval.sh edge stage.
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified.yaml
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [omni-edge] $*"; }

for BITS in 4 3 2; do
  M=/home/wangsf/maosw/used/model/qwen3_14B_omni_${BITS}bit
  OUT=results/edge_omni${BITS}
  log "=== OmniQuant ${BITS}bit stratified edge (GPU1) ==="
  rm -f eval/edge_task/results/*.json 2>/dev/null
  $PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" && {
      mkdir -p "$OUT"; cp eval/edge_task/results/*.json "$OUT"/;
      log "omni${BITS} edge OK -> $OUT/"; } \
      || log "omni${BITS} edge FAIL"
done
log "=== ALL OMNI EDGE DONE ==="
