#!/bin/bash
# rot+VQ LoRA-QAT end-to-end: freeze rot+VQ fake-quant base + train LoRA ->
# merge (orig base + LoRA delta) FP16 -> re-quantize with make_wsq_rot_vq
# (fake-quant, deployment 口径, no extra params) -> general eval.
# This is the *valid* deployment metric for the rot+VQ QAT variant.
# Usage: run_wsq_rotvq_qat.sh <bits> <vq_dim> [stages]   e.g. 2 4 general
set -u
BITS="${1:?usage: run_wsq_rotvq_qat.sh <bits> <vq_dim> [stages]}"
VQD="${2:?usage: run_wsq_rotvq_qat.sh <bits> <vq_dim> [stages]}"
STAGES="${3:-general}"
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
BASE=/home/wangsf/maosw/used/model/qwen3_14B
MERGED=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_rotvq${VQD}_qat_merged
DEPLOY=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_rotvq${VQD}_qat_fq
TAG=wsq${BITS}_rotvq${VQD}_qat
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$TAG] $*"; }

log "=== rot+VQ LoRA-QAT (bits=$BITS d=$VQD stages=$STAGES) -> merged $MERGED ==="
$PY scripts/run_wsq_qat.py --model "$BASE" --bits "$BITS" --rot-vq --vq-dim "$VQD" \
    --stages "$STAGES" --save-merged "$MERGED" \
    --result-file results/${TAG}_ppl.json \
  && log "QAT OK (merged -> $MERGED)" || { log "QAT FAIL"; exit 1; }

log "=== re-quant merged -> rot+VQ fake-quant deploy ($DEPLOY) ==="
$PY scripts/make_wsq_rot_vq_fakequant.py --model "$MERGED" --bits "$BITS" --vq-dim "$VQD" \
    --output-dir "$DEPLOY" \
  && log "requant OK -> $DEPLOY" || { log "requant FAIL"; exit 1; }

log "=== general eval (edge skipped) on rot+VQ QAT deploy model ==="
$PY scripts/run_comprehensive_eval.py --model "$DEPLOY" --mode full $NE \
    --display-name "qwen3_14B_${TAG}" --output "results/${TAG}_full_eval.json" \
  && log "general eval OK -> results/${TAG}_full_eval.json" || log "general eval FAIL"
log "=== $TAG ALL DONE ==="
