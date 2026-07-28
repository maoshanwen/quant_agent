#!/bin/bash
# Cross-model standard benchmark evaluation
# Phase 1: Evaluate available models (GPU 0)
# Phase 2: Create missing QAT models (GPU 1)
# Phase 3: Evaluate newly created models

set +e  # continue on errors
cd /home/wangsf/maosw/quant_agent

PY="/home/wangsf/.conda/envs/quant_agent/bin/python"
OUTDIR="results/cross_model_bench"
mkdir -p "$OUTDIR"

LLAMA_FP16="/home/wangsf/maosw/used/model/llama3.1_8b_instruct"
LLAMA_AWQ="/home/wangsf/maosw/used/model/llama3.1_8b_instruct_awq_w4g128"
LLAMA_OURS_2="/home/wangsf/maosw/used/model/llama3.1_8b_wsq2_rotvq_qat"
LLAMA_OURS_3="/home/wangsf/maosw/used/model/llama3.1_8b_wsq3_rotvq_qat"
GEMMA_FP16="/home/wangsf/maosw/used/model/gemma2_9B"
GEMMA_AWQ="/home/wangsf/maosw/used/model/gemma2_9B_awq_w4g128"
GEMMA_OURS_2="/home/wangsf/maosw/used/model/gemma2_9B_wsq2_rotvq_qat"
GEMMA_OURS_3="/home/wangsf/maosw/used/model/gemma2_9B_wsq3_rotvq_qat"

echo "========================================="
echo "Phase 1: Evaluate available models (GPU 0)"
echo "========================================="

# Llama FP16
echo "[$(date +%H:%M:%S)] Evaluating Llama FP16..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$LLAMA_FP16" --mode quick --skip-hardware \
    --output "$OUTDIR/llama_fp16.json" 2>&1 | tee "$OUTDIR/llama_fp16.log"

# Llama AWQ@4
echo "[$(date +%H:%M:%S)] Evaluating Llama AWQ@4..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$LLAMA_AWQ" --mode quick --skip-hardware \
    --output "$OUTDIR/llama_awq4.json" 2>&1 | tee "$OUTDIR/llama_awq4.log"

# Llama Ours@2
echo "[$(date +%H:%M:%S)] Evaluating Llama Ours@2..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$LLAMA_OURS_2" --mode quick --skip-hardware \
    --output "$OUTDIR/llama_ours2.json" 2>&1 | tee "$OUTDIR/llama_ours2.log"

# Gemma FP16
echo "[$(date +%H:%M:%S)] Evaluating Gemma FP16..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$GEMMA_FP16" --mode quick --skip-hardware \
    --output "$OUTDIR/gemma_fp16.json" 2>&1 | tee "$OUTDIR/gemma_fp16.log"

echo "========================================="
echo "Phase 2: Create missing QAT models (GPU 1)"
echo "========================================="

# Llama Ours@3 (3-bit, d=5)
if [ ! -d "$LLAMA_OURS_3" ]; then
    echo "[$(date +%H:%M:%S)] Training Llama Ours@3 (3-bit, d=5)..."
    CUDA_VISIBLE_DEVICES=1 $PY scripts/run_wsq_qat.py \
        --model "$LLAMA_FP16" \
        --bits 3 --vq-dim 5 --rot-vq \
        --group-size 128 --lora-rank 16 --lora-alpha 32 \
        --max-seq-len 1024 \
        --save-merged "$LLAMA_OURS_3" \
        2>&1 | tee "$OUTDIR/llama_ours3_qat.log"
fi

# Gemma Ours@2 (2-bit, d=8)
if [ ! -d "$GEMMA_OURS_2" ]; then
    echo "[$(date +%H:%M:%S)] Training Gemma Ours@2 (2-bit, d=8)..."
    CUDA_VISIBLE_DEVICES=1 $PY scripts/run_wsq_qat.py \
        --model "$GEMMA_FP16" \
        --bits 2 --vq-dim 8 --rot-vq \
        --group-size 128 --lora-rank 16 --lora-alpha 32 \
        --max-seq-len 1024 \
        --save-merged "$GEMMA_OURS_2" \
        2>&1 | tee "$OUTDIR/gemma_ours2_qat.log"
fi

# Gemma Ours@3 (3-bit, d=5)
if [ ! -d "$GEMMA_OURS_3" ]; then
    echo "[$(date +%H:%M:%S)] Training Gemma Ours@3 (3-bit, d=5)..."
    CUDA_VISIBLE_DEVICES=1 $PY scripts/run_wsq_qat.py \
        --model "$GEMMA_FP16" \
        --bits 3 --vq-dim 5 --rot-vq \
        --group-size 128 --lora-rank 16 --lora-alpha 32 \
        --max-seq-len 1024 \
        --save-merged "$GEMMA_OURS_3" \
        2>&1 | tee "$OUTDIR/gemma_ours3_qat.log"
fi

echo "========================================="
echo "Phase 3: Evaluate newly created models (GPU 0)"
echo "========================================="

# Llama Ours@3
if [ -d "$LLAMA_OURS_3" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Llama Ours@3..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model "$LLAMA_OURS_3" --mode quick --skip-hardware \
        --output "$OUTDIR/llama_ours3.json" 2>&1 | tee "$OUTDIR/llama_ours3.log"
fi

# Gemma Ours@2
if [ -d "$GEMMA_OURS_2" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Gemma Ours@2..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model "$GEMMA_OURS_2" --mode quick --skip-hardware \
        --output "$OUTDIR/gemma_ours2.json" 2>&1 | tee "$OUTDIR/gemma_ours2.log"
fi

# Gemma Ours@3
if [ -d "$GEMMA_OURS_3" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Gemma Ours@3..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model "$GEMMA_OURS_3" --mode quick --skip-hardware \
        --output "$OUTDIR/gemma_ours3.json" 2>&1 | tee "$OUTDIR/gemma_ours3.log"
fi

echo "========================================="
echo "All done! Results in $OUTDIR/"
echo "========================================="
ls -la "$OUTDIR/"*.json 2>/dev/null
