#!/bin/bash
# 重训旗舰版：WSQ2+Rot+VQ(d=8)+QAT，加入三个边缘任务数据
# stages: general → simuhome → matplot → chinatravel
# FP16 评测结果作为参考训练数据
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python

BASE=/home/wangsf/maosw/used/model/qwen3_14B
MERGED=/home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_v2_merged
DEPLOY=/home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_v2_fq
TAG=wsq2_rotvq8_qat_v2

# FP16 评测结果路径（作为参考训练数据）
FP16_RESULTS=/home/wangsf/maosw/quant_agent/results/edge_2bit_samples/fp16
MATPLOT_FP16=${FP16_RESULTS}/matplot_results.json
CHINATRAVEL_FP16=${FP16_RESULTS}/chinatravel_results.json

log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$TAG] $*"; }

log "=== rot+VQ LoRA-QAT v2 (bits=2 d=8 stages=general,simuhome,matplot,chinatravel) ==="
log "=== with FP16 reference data for matplot & chinatravel ==="

$PY scripts/run_wsq_qat.py \
    --model "$BASE" --bits 2 --rot-vq --vq-dim 8 \
    --stages general,simuhome,matplot,chinatravel \
    --general-samples 2000 \
    --task-samples 500 \
    --epochs 1.0 \
    --max-seq-len 2048 \
    --matplot-fp16-results "$MATPLOT_FP16" \
    --chinatravel-fp16-results "$CHINATRAVEL_FP16" \
    --save-merged "$MERGED" \
    --result-file results/${TAG}_ppl.json \
  && log "QAT train OK -> $MERGED" || { log "QAT train FAIL"; exit 1; }

log "=== re-quant merged -> rot+VQ fake-quant deploy ($DEPLOY) ==="
$PY scripts/make_wsq_rot_vq_fakequant.py --model "$MERGED" --bits 2 --vq-dim 8 \
    --output-dir "$DEPLOY" \
  && log "requant OK -> $DEPLOY" || { log "requant FAIL"; exit 1; }

log "=== $TAG ALL DONE ==="
