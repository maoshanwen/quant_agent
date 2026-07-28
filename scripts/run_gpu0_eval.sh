#!/bin/bash
# GPU 0: Evaluate Llama AWQ + Qwen3-14B models (no edge tasks)
set +e
cd /home/wangsf/maosw/quant_agent

PY="/home/wangsf/.conda/envs/quant_agent/bin/python"
OUTDIR="results/cross_model_bench"
mkdir -p "$OUTDIR"

# Re-run Llama AWQ (was killed earlier)
if [ ! -f "$OUTDIR/llama_awq4.json" ]; then
    echo "[$(date +%H:%M:%S)] Re-evaluating Llama AWQ@4..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model /home/wangsf/maosw/used/model/llama3.1_8b_instruct_awq_w4g128 \
        --mode quick --skip-hardware \
        --output "$OUTDIR/llama_awq4.json" 2>&1 | tee "$OUTDIR/llama_awq4.log"
fi

# Qwen3-14B FP16
if [ ! -f "$OUTDIR/qwen_fp16.json" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Qwen3-14B FP16..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model /home/wangsf/maosw/used/model/qwen3_14B \
        --mode quick --skip-hardware \
        --output "$OUTDIR/qwen_fp16.json" 2>&1 | tee "$OUTDIR/qwen_fp16.log"
fi

# Qwen3-14B AWQ@4
if [ ! -f "$OUTDIR/qwen_awq4.json" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Qwen3-14B AWQ@4..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model /home/wangsf/maosw/used/model/qwen3_14B_awq_w4g128 \
        --mode quick --skip-hardware \
        --output "$OUTDIR/qwen_awq4.json" 2>&1 | tee "$OUTDIR/qwen_awq4.log"
fi

# Qwen3-14B Ours@3
if [ ! -f "$OUTDIR/qwen_ours3.json" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Qwen3-14B Ours@3..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model /home/wangsf/maosw/used/model/qwen3_14B_wsq3_rotvq5_qat_fq \
        --mode quick --skip-hardware \
        --output "$OUTDIR/qwen_ours3.json" 2>&1 | tee "$OUTDIR/qwen_ours3.log"
fi

# Qwen3-14B Ours@2
if [ ! -f "$OUTDIR/qwen_ours2.json" ]; then
    echo "[$(date +%H:%M:%S)] Evaluating Qwen3-14B Ours@2..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model /home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_fq \
        --mode quick --skip-hardware \
        --output "$OUTDIR/qwen_ours2.json" 2>&1 | tee "$OUTDIR/qwen_ours2.log"
fi

echo "========================================="
echo "GPU 0 evaluations done!"
echo "========================================="
ls -la "$OUTDIR/"*.json 2>/dev/null
