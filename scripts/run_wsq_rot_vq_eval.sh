#!/bin/bash
# 全模型 旋转+VQ 码本 (fake-quant) -> 通用评测. 对照: WSQ2-rot(标量) 已有 results/wsq2_rot_full_eval.json.
# Usage: run_wsq_rot_vq_eval.sh <bits> <vq_dim>   e.g. 2 4
set -u
BITS="${1:?usage: run_wsq_rot_vq_eval.sh <bits> <vq_dim>}"
VQD="${2:?usage: run_wsq_rot_vq_eval.sh <bits> <vq_dim>}"
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
BASE=/home/wangsf/maosw/used/model/qwen3_14B
OUT=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_rotvq${VQD}_fq
TAG=wsq${BITS}_rotvq${VQD}
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$TAG] $*"; }

log "=== make rot+VQ fake-quant WSQ ${BITS}bit d=${VQD} -> $OUT ==="
$PY scripts/make_wsq_rot_vq_fakequant.py --model "$BASE" --bits "$BITS" --vq-dim "$VQD" \
    --output-dir "$OUT" \
  && log "make OK -> $OUT" || { log "make FAIL"; exit 1; }

log "=== general eval (edge skipped) on $OUT ==="
$PY scripts/run_comprehensive_eval.py --model "$OUT" --mode full $NE \
    --display-name "qwen3_14B_${TAG}" --output "results/${TAG}_full_eval.json" \
  && log "general eval OK -> results/${TAG}_full_eval.json" || log "general eval FAIL"
log "=== $TAG ALL DONE ==="
