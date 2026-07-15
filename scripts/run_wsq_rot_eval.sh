#!/bin/bash
# 全模型 WSQ Nbit + Hadamard 旋转 (fake-quant) -> 通用评测.
# 无旋转基线已有 results/wsq${BITS}_full_eval.json (WSQ2=PPL 676159), 此处只跑旋转版.
# Usage: run_wsq_rot_eval.sh <bits>   (bits in {2,3})
set -u
BITS="${1:?usage: run_wsq_rot_eval.sh <bits>}"
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
BASE=/home/wangsf/maosw/used/model/qwen3_14B
ROT=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_rot_fq
TAG=wsq${BITS}_rot
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$TAG] $*"; }

log "=== make rot fake-quant WSQ ${BITS}bit -> $ROT ==="
$PY scripts/make_wsq_rot_fakequant.py --model "$BASE" --bits "$BITS" \
    --output-dir "$ROT" \
  && log "make OK -> $ROT" || { log "make FAIL"; exit 1; }

log "=== general eval (edge skipped) on $ROT ==="
$PY scripts/run_comprehensive_eval.py --model "$ROT" --mode full $NE \
    --display-name "qwen3_14B_${TAG}" --output "results/${TAG}_full_eval.json" \
  && log "general eval OK -> results/${TAG}_full_eval.json" || log "general eval FAIL"
log "=== $TAG ALL DONE ==="
