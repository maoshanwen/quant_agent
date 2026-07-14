#!/bin/bash
# Recovery: OmniQuant 3bit then 2bit stratified edge, STRICTLY SEQUENTIAL on one
# GPU (single 14B job at a time) to stay within the nomad memory cgroup and avoid
# the OOM-kill that happened when two edge jobs ran concurrently.
# omni4 edge already saved in results/edge_omni4.
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified.yaml
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [omni-edge32] $*"; }

for BITS in 3 2; do
  M=/home/wangsf/maosw/used/model/qwen3_14B_omni_${BITS}bit
  OUT=results/edge_omni${BITS}
  log "=== OmniQuant ${BITS}bit stratified edge (GPU0, sequential) ==="
  rm -f eval/edge_task/results/*.json 2>/dev/null
  $PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" && {
      mkdir -p "$OUT"; cp eval/edge_task/results/*.json "$OUT"/;
      log "omni${BITS} edge OK -> $OUT/"; } \
      || log "omni${BITS} edge FAIL"
done
log "=== OMNI 3/2 EDGE DONE ==="
