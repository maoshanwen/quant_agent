#!/bin/bash
# Table 9: Weight Absorption vs Parameter-Attached Deployment
#   Method A (Absorb): QAT -> merge LoRA -> re-quantize -> 真N-bit PPL
#   Method B (Adapter): N-bit fake-quant base + FP16 LoRA -> PPL (= ppl_post_qat from run_wsq_qat.py)
#   Method C (FP16): merge LoRA -> FP16 -> PPL (upper bound)
# Runs on n1 GPU 0
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=0

BASE=/home/wangsf/maosw/used/model/qwen3_14B
BITS=2
VQD=8
TAG=requant_vs_adapter
MERGED=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_rotvq${VQD}_${TAG}_merged
DEPLOY=/home/wangsf/maosw/used/model/qwen3_14B_wsq${BITS}_rotvq${VQD}_${TAG}_fq
RESULT=results/${TAG}.json

log(){ echo "[$(date '+%m-%d %H:%M:%S')] [${TAG}] $*"; }

# ============================================================
# Stage 1: QAT training -> gets Method B PPL
# ============================================================
log "=== Stage 1: QAT training (2-bit WSQ+Rot+VQ d=8, general stage) ==="
$PY scripts/run_wsq_qat.py \
    --model "$BASE" --bits "$BITS" --rot-vq --vq-dim "$VQD" \
    --stages general --save-merged "$MERGED" --result-file "$RESULT" \
  && log "QAT OK" || { log "QAT FAIL"; exit 1; }

METHOD_B_PPL=$($PY -c "import json; d=json.load(open('${RESULT}')); print(d.get('ppl_post_qat','N/A'))")
METHOD_PRE_PPL=$($PY -c "import json; d=json.load(open('${RESULT}')); print(d.get('ppl_pre_qat','N/A'))")
log "Pre-QAT (pure WSQ) PPL = $METHOD_PRE_PPL"
log "Method B (Quant+LoRA adapter) PPL = $METHOD_B_PPL"

# ============================================================
# Stage 2: Method C - merged FP16 eval (upper bound)
# ============================================================
log "=== Stage 2: Method C - evaluate merged FP16 ==="
$PY scripts/eval_ppl_only.py \
    --model "$MERGED" \
    --output "results/${TAG}_fp16_ppl.json" \
  && log "Method C eval OK" || log "Method C eval FAIL"

METHOD_C_PPL=$($PY -c "
import json
with open('results/${TAG}_fp16_ppl.json') as f:
    d = json.load(f)
for k,v in d.items():
    if 'perplexity' in v:
        print(v['perplexity']); break
")

# ============================================================
# Stage 3: Method A - re-quantize merged -> deploy, then eval
# ============================================================
log "=== Stage 3: Method A - re-quantize to 2-bit ==="
$PY scripts/make_wsq_rot_vq_fakequant.py \
    --model "$MERGED" --bits "$BITS" --vq-dim "$VQD" \
    --output-dir "$DEPLOY" \
  && log "Re-quant OK" || { log "Re-quant FAIL"; exit 1; }

log "=== Stage 3b: Method A - eval deploy ==="
$PY scripts/eval_ppl_only.py \
    --model "$DEPLOY" \
    --output "results/${TAG}_fq_ppl.json" \
  && log "Method A eval OK" || log "Method A eval FAIL"

METHOD_A_PPL=$($PY -c "
import json
with open('results/${TAG}_fq_ppl.json') as f:
    d = json.load(f)
for k,v in d.items():
    if 'perplexity' in v:
        print(v['perplexity']); break
")

# ============================================================
# Summary
# ============================================================
log "============================================"
log "Table 9 Results Summary:"
log "  Pre-QAT (pure WSQ):  $METHOD_PRE_PPL"
log "  Method B (Adapter):  $METHOD_B_PPL"
log "  Method A (Absorb):   $METHOD_A_PPL"
log "  Method C (FP16):     $METHOD_C_PPL"
log "============================================"
