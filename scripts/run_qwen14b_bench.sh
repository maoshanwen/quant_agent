#!/bin/bash
# Qwen3-14B standard benchmark evaluation
set +e
cd /home/wangsf/maosw/quant_agent

PY="/home/wangsf/.conda/envs/quant_agent/bin/python"
OUTDIR="results/cross_model_bench"
mkdir -p "$OUTDIR"

QWEN_FP16="/home/wangsf/maosw/used/model/qwen3_14B"
QWEN_AWQ="/home/wangsf/maosw/used/model/qwen3_14B_awq_w4g128"
QWEN_OURS_3="/home/wangsf/maosw/used/model/qwen3_14B_wsq3_rotvq5_qat_fq"
QWEN_OURS_2="/home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_fq"

GPU=${1:-0}

# Qwen3-14B FP16
if [ ! -f "$OUTDIR/qwen_fp16.json" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Qwen3-14B FP16..."
    CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_comprehensive_eval.py \
        --model "$QWEN_FP16" --mode quick --skip-hardware \
        --output "$OUTDIR/qwen_fp16.json" 2>&1 | tee "$OUTDIR/qwen_fp16.log"
fi

# Qwen3-14B AWQ@4
if [ ! -f "$OUTDIR/qwen_awq4.json" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Qwen3-14B AWQ@4..."
    CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_comprehensive_eval.py \
        --model "$QWEN_AWQ" --mode quick --skip-hardware \
        --output "$OUTDIR/qwen_awq4.json" 2>&1 | tee "$OUTDIR/qwen_awq4.log"
fi

# Qwen3-14B Ours@3 (already have full eval, but run quick for consistency)
if [ ! -f "$OUTDIR/qwen_ours3.json" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Qwen3-14B Ours@3..."
    CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_comprehensive_eval.py \
        --model "$QWEN_OURS_3" --mode quick --skip-hardware \
        --output "$OUTDIR/qwen_ours3.json" 2>&1 | tee "$OUTDIR/qwen_ours3.log"
fi

# Qwen3-14B Ours@2
if [ ! -f "$OUTDIR/qwen_ours2.json" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Qwen3-14B Ours@2..."
    CUDA_VISIBLE_DEVICES=$GPU $PY scripts/run_comprehensive_eval.py \
        --model "$QWEN_OURS_2" --mode quick --skip-hardware \
        --output "$OUTDIR/qwen_ours2.json" 2>&1 | tee "$OUTDIR/qwen_ours2.log"
fi

echo "========================================="
echo "Qwen3-14B evaluation done!"
echo "========================================="
ls -la "$OUTDIR/qwen_"*.json 2>/dev/null
