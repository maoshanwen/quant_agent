#!/bin/bash
# WSQ LoRA-QAT full run: train (general+task, STE) -> save merged FP model
# -> general-only comprehensive eval (edge skipped). One 14B job at a time
# (serial single job) to stay within a single nomad memory cgroup.
# Usage: run_wsq_qat_full.sh <bits>   (bits in {2,3})
set -u
BITS="${1:?usage: run_wsq_qat_full.sh <bits>}"
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
BASE=/home/wangsf/maosw/used/model/qwen3_14B
MERGED=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_qat
TAG=wsq${BITS}_qat
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$TAG] $*"; }

log "=== QAT train (general,task) bits=$BITS -> $MERGED ==="
$PY scripts/run_wsq_qat.py --model "$BASE" --bits "$BITS" \
    --stages general,task \
    --save-merged "$MERGED" \
    --result-file results/${TAG}_ppl.json \
  && log "QAT train OK -> $MERGED" || { log "QAT train FAIL"; exit 1; }

log "=== general eval (edge skipped) on merged QAT model ==="
$PY scripts/run_comprehensive_eval.py --model "$MERGED" --mode full $NE \
    --display-name "qwen3_14B_${TAG}" --output "results/${TAG}_full_eval.json" \
  && log "general eval OK -> results/${TAG}_full_eval.json" || log "general eval FAIL"
log "=== $TAG ALL DONE ==="
