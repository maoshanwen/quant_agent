#!/bin/bash
# QAT training for missing cross-model models (GPU 1)
set +e
cd /home/wangsf/maosw/quant_agent

PY="/home/wangsf/.conda/envs/quant_agent/bin/python"
OUTDIR="results/cross_model_bench"
mkdir -p "$OUTDIR"

LLAMA_FP16="/home/wangsf/maosw/used/model/llama3.1_8b_instruct"
LLAMA_OURS_3="/home/wangsf/maosw/used/model/llama3.1_8b_wsq3_rotvq_qat"
GEMMA_FP16="/home/wangsf/maosw/used/model/gemma2_9B"
GEMMA_OURS_2="/home/wangsf/maosw/used/model/gemma2_9B_wsq2_rotvq_qat"
GEMMA_OURS_3="/home/wangsf/maosw/used/model/gemma2_9B_wsq3_rotvq_qat"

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
    echo "[$(date +%H:%M:%S)] Llama Ours@3 done."
else
    echo "Llama Ours@3 already exists, skipping."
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
    echo "[$(date +%H:%M:%S)] Gemma Ours@2 done."
else
    echo "Gemma Ours@2 already exists, skipping."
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
    echo "[$(date +%H:%M:%S)] Gemma Ours@3 done."
else
    echo "Gemma Ours@3 already exists, skipping."
fi

echo "========================================="
echo "All QAT training done!"
echo "========================================="
