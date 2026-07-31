#!/bin/bash
# WSQ 4-bit RotVQ QAT for Llama 3.1 8B and Gemma 2 9B (cross-model supplement)
# Stages: general,simuhome,matplot,chinatravel (all evaluation datasets)
set -u

MAOSW=/home/wangsf/maosw
RES=$MAOSW/quant_agent/results/cross_model_bench/wsq4_supplement
mkdir -p "$RES"

PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export HF_ENDPOINT=https://hf-mirror.com

LLAMA_FP16="$MAOSW/used/model/llama3.1_8b_instruct"
GEMMA_FP16="$MAOSW/used/model/gemma2_9B"

LLAMA_MERGED="$MAOSW/used/model/llama3.1_8b_wsq4_rotvq4_qat_merged"
LLAMA_DEPLOY="$MAOSW/used/model/llama3.1_8b_wsq4_rotvq4_qat_fq"
GEMMA_MERGED="$MAOSW/used/model/gemma2_9B_wsq4_rotvq4_qat_merged"
GEMMA_DEPLOY="$MAOSW/used/model/gemma2_9B_wsq4_rotvq4_qat_fq"

# Edge task data paths
SIMUHOME_DATA="$MAOSW/quant_agent/eval/edge_task/SimuHome/data/benchmark"
MATPLOT_DATA="$MAOSW/quant_agent/eval/edge_task/MatPlotAgent/benchmark_data"
CHINATRAVEL_DATA="$MAOSW/quant_agent/eval/edge_task/eval_stratified/chinatravel"

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

cd "$MAOSW/quant_agent"

# ============================================================
# Llama 3.1 8B — WSQ 4-bit QAT (all stages)
# ============================================================
if [ ! -d "$LLAMA_DEPLOY" ]; then
    log "=== Llama 3.1 8B: WSQ 4-bit QAT (stages=general,simuhome,matplot,chinatravel) ==="
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_wsq_qat.py \
        --model "$LLAMA_FP16" \
        --bits 4 --rot-vq --vq-dim 4 \
        --stages general,simuhome,matplot,chinatravel \
        --general-samples 2000 --task-samples 500 \
        --epochs 1.0 --max-seq-len 2048 \
        --matplot-data "$MATPLOT_DATA" \
        --chinatravel-data "$CHINATRAVEL_DATA" \
        --save-merged "$LLAMA_MERGED" \
        --result-file "$RES/llama_wsq4_qat_ppl.json" \
        2>&1 | tee "$RES/llama_wsq4_qat.log"

    log "=== Llama: re-quant -> fake-quant deploy ==="
    $PY scripts/make_wsq_rot_vq_fakequant.py \
        --model "$LLAMA_MERGED" --bits 4 --vq-dim 4 \
        --output-dir "$LLAMA_DEPLOY" \
        2>&1 | tee "$RES/llama_wsq4_requant.log"
    log "Llama 4-bit QAT + requant done."
else
    log "Llama 4-bit deploy already exists, skipping training."
fi

log "=== Llama: comprehensive eval (quick mode) ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$LLAMA_DEPLOY" \
    --mode quick --skip-hardware \
    --display-name "Llama3.1_8B_WSQ4_RotVQ4_QAT" \
    --output "$RES/llama_wsq4_full_eval.json" \
    2>&1 | tee "$RES/llama_wsq4_eval.log"
log "Llama eval done."

# ============================================================
# Gemma 2 9B — WSQ 4-bit QAT (all stages)
# ============================================================
if [ ! -d "$GEMMA_DEPLOY" ]; then
    log "=== Gemma 2 9B: WSQ 4-bit QAT (stages=general,simuhome,matplot,chinatravel) ==="
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_wsq_qat.py \
        --model "$GEMMA_FP16" \
        --bits 4 --rot-vq --vq-dim 4 \
        --stages general,simuhome,matplot,chinatravel \
        --general-samples 2000 --task-samples 500 \
        --epochs 1.0 --max-seq-len 2048 \
        --matplot-data "$MATPLOT_DATA" \
        --chinatravel-data "$CHINATRAVEL_DATA" \
        --save-merged "$GEMMA_MERGED" \
        --result-file "$RES/gemma_wsq4_qat_ppl.json" \
        2>&1 | tee "$RES/gemma_wsq4_qat.log"

    log "=== Gemma: re-quant -> fake-quant deploy ==="
    $PY scripts/make_wsq_rot_vq_fakequant.py \
        --model "$GEMMA_MERGED" --bits 4 --vq-dim 4 \
        --output-dir "$GEMMA_DEPLOY" \
        2>&1 | tee "$RES/gemma_wsq4_requant.log"
    log "Gemma 4-bit QAT + requant done."
else
    log "Gemma 4-bit deploy already exists, skipping training."
fi

log "=== Gemma: comprehensive eval (quick mode) ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$GEMMA_DEPLOY" \
    --mode quick --skip-hardware \
    --display-name "Gemma2_9B_WSQ4_RotVQ4_QAT" \
    --output "$RES/gemma_wsq4_full_eval.json" \
    2>&1 | tee "$RES/gemma_wsq4_eval.log"
log "Gemma eval done."

log "========================================="
log "ALL DONE! Results in $RES/"
log "========================================="
