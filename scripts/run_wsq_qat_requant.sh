#!/bin/bash
# Re-quantize a QAT merged FP model (base + merged LoRA, currently stored as
# dense FP16) into a packed WSQ Nbit model, then general-only eval. This is the
# *valid* QAT deployment metric: quant(W + LoRA). The full_eval produced by
# run_wsq_qat_full.sh on the un-requantized merged model is NOT valid.
# Usage: run_wsq_qat_requant.sh <bits>   (bits in {2,3})
set -u
BITS="${1:?usage: run_wsq_qat_requant.sh <bits>}"
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
MERGED=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_qat
PACKED=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_qat_packed
TAG=wsq${BITS}_qat_packed
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$TAG] $*"; }

if [ ! -d "$MERGED" ]; then log "MERGED MISSING: $MERGED — skip"; exit 2; fi

log "=== re-quant merged -> WSQ ${BITS}bit packed ($PACKED) ==="
CUDA_VISIBLE_DEVICES= $PY scripts/run_nf4_quant.py --model "$MERGED" --bits "$BITS" \
    --output-dir "$PACKED" --skip-eval --skip-baseline \
    --result-file results/${TAG}_requant.json \
  && log "requant OK -> $PACKED" || { log "requant FAIL"; exit 1; }

log "=== general eval (edge skipped) on packed QAT model ==="
$PY scripts/run_comprehensive_eval.py --model "$PACKED" --mode full $NE \
    --display-name "qwen3_14B_${TAG}" --output "results/${TAG}_full_eval.json" \
  && log "general eval OK -> results/${TAG}_full_eval.json" || log "general eval FAIL"
log "=== $TAG ALL DONE ==="
