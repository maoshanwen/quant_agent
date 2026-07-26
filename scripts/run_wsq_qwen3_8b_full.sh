#!/bin/bash
# WSQ+Rot+VQ+QAT on Qwen3-8B - 全量评测
# GPU 1 (与EfficientQAT并行)
set -u

MAOSW=/home/wangsf/maosw
RES=$MAOSW/quant_agent/results/qwen3_8b/wsq4_rotvq4_qat
mkdir -p $RES

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

QA_PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export HF_ENDPOINT=https://hf-mirror.com
export CUDA_VISIBLE_DEVICES=1

MODEL=$MAOSW/used/model/qwen3_8B
cd $MAOSW/quant_agent

# ============================================================
# Part 1: QAT Training (general stage)
# ============================================================
log "=== Part 1: QAT Training ==="
$QA_PY scripts/run_wsq_qat.py \
    --model "$MODEL" \
    --bits 4 \
    --rot-vq \
    --vq-dim 4 \
    --stages general \
    --general-samples 2000 \
    --epochs 1.0 \
    --max-seq-len 2048 \
    --save-merged $MAOSW/used/model/qwen3_8b_wsq4_rotvq4_qat_merged \
    --result-file $RES/qat_ppl.json \
    2>&1 | tee $RES/qat_train.log

log "QAT training done"

# ============================================================
# Part 2: Re-quantization
# ============================================================
log "=== Part 2: Re-quantization ==="
$QA_PY scripts/make_wsq_rot_vq_fakequant.py \
    --model $MAOSW/used/model/qwen3_8b_wsq4_rotvq4_qat_merged \
    --bits 4 --vq-dim 4 \
    --output-dir $MAOSW/used/model/qwen3_8b_wsq4_rotvq4_qat_fq \
    2>&1 | tee $RES/requant.log

log "Re-quantization done"

# ============================================================
# Part 3: PPL Evaluation
# ============================================================
log "=== Part 3: PPL Evaluation ==="
$QA_PY scripts/eval_ppl_only.py \
    --model $MAOSW/used/model/qwen3_8b_wsq4_rotvq4_qat_fq \
    --output $RES/ppl.json \
    2>&1 | tee $RES/ppl_eval.log

log "PPL eval done"

# ============================================================
# Part 4: Edge Task Evaluation
# ============================================================
log "=== Part 4: Edge Task Evaluation ==="
$QA_PY scripts/run_comprehensive_eval.py \
    --model $MAOSW/used/model/qwen3_8b_wsq4_rotvq4_qat_fq \
    --mode full \
    --simuhome-data $MAOSW/quant_agent/eval/edge_task/SimuHome/data/benchmark \
    --matplot-data $MAOSW/quant_agent/eval/edge_task/MatPlotAgent/benchmark_data \
    --chinatravel-data $MAOSW/quant_agent/eval/edge_task/eval_stratified/chinatravel \
    --display-name "Qwen3-8B_WSQ4_RotVQ4_QAT" \
    --output $RES/full_eval.json \
    2>&1 | tee $RES/edge_eval.log

log "=== ALL DONE ==="
log "Results in $RES/"
