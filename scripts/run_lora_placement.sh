#!/bin/bash
# E-P5: LoRA Placement Ablation 并行调度脚本
# 在 n1 (4×A100-40GB) 上运行
#
# 用法: bash scripts/run_lora_placement.sh
set -e

cd /home/wangsf/quant_agent

MODEL="/home/wangsf/maosw/used/model/qwen3_14B"
BITS=2
VQ_DIM=8
OUT_DIR="results/exp_lora_placement"
DIAG_FILE="${OUT_DIR}/diagnosis.json"

mkdir -p "$OUT_DIR"

# 激活 conda 环境
source /opt/conda/etc/profile.d/conda.sh
conda activate quant_agent

# ============================================================
# Phase 1: 诊断 (GPU 0, ~5 min)
# ============================================================
echo "============================================"
echo "Phase 1: Diagnosis (GPU 0)"
echo "============================================"
CUDA_VISIBLE_DEVICES=0 python scripts/exp_lora_placement.py \
    --phase diagnose \
    --model "$MODEL" \
    --bits $BITS \
    --vq-dim $VQ_DIM \
    --kmeans-iters 5 \
    --diagnosis-file "$DIAG_FILE" \
    --rotvq-cache "${OUT_DIR}/rotvq_weights.pt" \
    2>&1 | tee "${OUT_DIR}/diagnosis.log"

echo ""
echo "Diagnosis complete. Jump layers saved to ${DIAG_FILE}"
echo ""

# ============================================================
# Phase 2: 3 臂并行训练 (GPU 0,1,2, ~30-60 min each)
# ============================================================
echo "============================================"
echo "Phase 2: Training 3 arms in parallel"
echo "  GPU 0: arm=jump"
echo "  GPU 1: arm=random"
echo "  GPU 2: arm=all  (= 纯 QAT 对照)"
echo "============================================"

CUDA_VISIBLE_DEVICES=0 python scripts/exp_lora_placement.py \
    --phase train --arm jump \
    --model "$MODEL" --bits $BITS --vq-dim $VQ_DIM \
    --diagnosis-file "$DIAG_FILE" \
    --rotvq-cache "${OUT_DIR}/rotvq_weights.pt" \
    --result-file "${OUT_DIR}/arm_jump.json" \
    > "${OUT_DIR}/arm_jump.log" 2>&1 &
PID_JUMP=$!

CUDA_VISIBLE_DEVICES=1 python scripts/exp_lora_placement.py \
    --phase train --arm random \
    --model "$MODEL" --bits $BITS --vq-dim $VQ_DIM \
    --diagnosis-file "$DIAG_FILE" \
    --rotvq-cache "${OUT_DIR}/rotvq_weights.pt" \
    --result-file "${OUT_DIR}/arm_random.json" \
    > "${OUT_DIR}/arm_random.log" 2>&1 &
PID_RANDOM=$!

CUDA_VISIBLE_DEVICES=2 python scripts/exp_lora_placement.py \
    --phase train --arm all \
    --model "$MODEL" --bits $BITS --vq-dim $VQ_DIM \
    --diagnosis-file "$DIAG_FILE" \
    --rotvq-cache "${OUT_DIR}/rotvq_weights.pt" \
    --result-file "${OUT_DIR}/arm_all.json" \
    > "${OUT_DIR}/arm_all.log" 2>&1 &
PID_ALL=$!

echo "PIDs: jump=$PID_JUMP random=$PID_RANDOM all=$PID_ALL"
echo "Logs: ${OUT_DIR}/arm_{jump,random,all}.log"
echo ""
echo "Waiting for all arms to finish..."

# 等待所有臂完成
FAIL=0
wait $PID_JUMP || { echo "arm_jump FAILED"; FAIL=1; }
wait $PID_RANDOM || { echo "arm_random FAILED"; FAIL=1; }
wait $PID_ALL || { echo "arm_all FAILED"; FAIL=1; }

echo ""
if [ $FAIL -eq 0 ]; then
    echo "============================================"
    echo "All 3 arms completed successfully!"
    echo "============================================"
    echo ""
    echo "Results:"
    for arm in jump random all; do
        if [ -f "${OUT_DIR}/arm_${arm}.json" ]; then
            echo "--- ${arm} ---"
            python -c "import json; d=json.load(open('${OUT_DIR}/arm_${arm}.json')); print(f'  PPL: {d.get(\"ppl_pre_qat\",\"N/A\")} -> {d.get(\"ppl_post_qat\",\"N/A\")}  trainable_layers={d.get(\"n_trainable_layers\",\"?\")}  time={d.get(\"train_time_s\",\"?\")}s')"
        fi
    done
else
    echo "Some arms failed. Check logs in ${OUT_DIR}/"
    exit 1
fi
