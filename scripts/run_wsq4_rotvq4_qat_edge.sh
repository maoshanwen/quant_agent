#!/bin/bash
# 4-bit 全栈 (WSQ+Rot+VQ(d=4)+QAT) 边缘任务评测
# Pipeline: QAT训练 → 权重吸收 → fake-quant部署 → 边缘任务评测
# Usage: bash scripts/run_wsq4_rotvq4_qat_edge.sh [gpu_id]
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python

GPU=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}

BASE=/home/wangsf/maosw/used/model/qwen3_14B
MERGED=/home/wangsf/maosw/used/model/qwen3_14B_wsq4_rotvq4_qat_merged
DEPLOY=/home/wangsf/maosw/used/model/qwen3_14B_wsq4_rotvq4_qat_fq
TAG=wsq4_rotvq4_qat
TMP=eval/edge_task/results_wsq4
OUT=results/edge_${TAG}

FP16_RESULTS=/home/wangsf/maosw/quant_agent/results/edge_2bit_samples/fp16
MATPLOT_FP16=${FP16_RESULTS}/matplot_results.json
CHINATRAVEL_FP16=${FP16_RESULTS}/chinatravel_results.json

log(){ echo "[$(date '+%m-%d %H:%M:%S')] [$TAG] $*"; }

# ── Step 1: QAT 训练 (general + 三个边缘任务) ──
log "=== Step 1: QAT training (bits=4, d=4, stages=general,simuhome,matplot,chinatravel) ==="
$PY scripts/run_wsq_qat.py \
    --model "$BASE" --bits 4 --rot-vq --vq-dim 4 \
    --stages general,simuhome,matplot,chinatravel \
    --general-samples 2000 \
    --task-samples 500 \
    --epochs 1.0 \
    --max-seq-len 2048 \
    --matplot-fp16-results "$MATPLOT_FP16" \
    --chinatravel-fp16-results "$CHINATRAVEL_FP16" \
    --save-merged "$MERGED" \
    --result-file results/${TAG}_ppl.json \
  && log "QAT OK -> $MERGED" || { log "QAT FAIL"; exit 1; }

# ── Step 2: 权重吸收 → fake-quant 部署模型 ──
log "=== Step 2: re-quant merged -> rot+VQ fake-quant deploy ==="
$PY scripts/make_wsq_rot_vq_fakequant.py --model "$MERGED" --bits 4 --vq-dim 4 \
    --output-dir "$DEPLOY" \
  && log "requant OK -> $DEPLOY" || { log "requant FAIL"; exit 1; }

# ── Step 3: 边缘任务评测 ──
log "=== Step 3: edge task eval (stratified) ==="
CFG=eval/edge_task/config_stratified.yaml
rm -f "$TMP"/*.json 2>/dev/null
$PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$DEPLOY" --output-dir "$TMP" && {
    mkdir -p "$OUT"; cp "$TMP"/*.json "$OUT"/;
    log "edge OK -> $OUT/";
} || log "edge FAIL"

log "=== ALL DONE ==="
