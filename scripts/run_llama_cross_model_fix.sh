#!/bin/bash
# Llama 3.1 8B 补充实验 (修复后)
# 跑 OmniQuant @4/@3/@2 + Full-stack QAT @2 + WSQ NF4 eval
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
OMNI_PY=/home/wangsf/.conda/envs/bl_omni/bin/python

MODEL=/home/wangsf/maosw/used/model/llama3.1_8b_instruct
DATA=eval/edge_task/SimuHome/data/benchmark
RESULTS=results/cross_model_llama

mkdir -p "$RESULTS"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# ============================================================
# 1. OmniQuant @4/@3/@2 bit (fixed: auto_gptq installed)
# ============================================================
OMNI_BASE=/home/wangsf/maosw/quant_agent/baselines/OmniQuant
for BITS in 4 3 2; do
  OMNI_OUT=/home/wangsf/maosw/used/model/llama3.1_8b_omni_${BITS}bit
  log "=== OmniQuant ${BITS}-bit ==="
  
  if [ ! -d "$OMNI_OUT" ]; then
    log "Quantizing Llama with OmniQuant ${BITS}-bit..."
    cd "$OMNI_BASE"
    CUDA_VISIBLE_DEVICES=0 "$OMNI_PY" main.py \
      --model "$MODEL" --net "llama3.1-8b" \
      --epochs 20 --wbits "$BITS" --abits 16 --lwc --nsamples 128 \
      --output_dir "./log/llama_omni_${BITS}bit" \
      --save_dir "$OMNI_OUT" \
      && log "OmniQuant ${BITS}-bit quant DONE" || log "OmniQuant ${BITS}-bit quant FAIL"
    cd /home/wangsf/maosw/quant_agent
  fi
  
  if [ -d "$OMNI_OUT" ] && [ ! -f "$RESULTS/llama_omni_${BITS}bit_simuhome.json" ]; then
    log "Running OmniQuant ${BITS}-bit SimuHome..."
    $PY scripts/eval_cross_model_simuhome.py \
      --model "$OMNI_OUT" --data-path "$DATA" \
      --max-samples-per-level 30 \
      --output "$RESULTS/llama_omni_${BITS}bit_simuhome.json" \
      && log "OmniQuant ${BITS}-bit eval DONE" || log "OmniQuant ${BITS}-bit eval FAIL"
  fi
done

# ============================================================
# 2. Full-stack WSQ+Rot+VQ+QAT @2-bit (fixed: --save-merged)
# ============================================================
log "=== Full-stack WSQ+Rot+VQ+QAT @2-bit ==="
FULL_STACK_OUT=/home/wangsf/maosw/used/model/llama3.1_8b_wsq2_rotvq_qat
if [ ! -d "$FULL_STACK_OUT" ]; then
  log "Running full-stack QAT (this takes hours)..."
  $PY scripts/run_wsq_qat.py \
    --model "$MODEL" \
    --bits 2 --rot-vq --vq-dim 4 \
    --stages general,task \
    --task-data "$DATA" \
    --save-merged "$FULL_STACK_OUT" \
    && log "Full-stack QAT DONE" || log "Full-stack QAT FAIL"
fi
if [ -d "$FULL_STACK_OUT" ] && [ ! -f "$RESULTS/llama_fullstack_qat_simuhome.json" ]; then
  log "Running full-stack QAT SimuHome..."
  $PY scripts/eval_cross_model_simuhome.py \
    --model "$FULL_STACK_OUT" --data-path "$DATA" \
    --max-samples-per-level 30 \
    --output "$RESULTS/llama_fullstack_qat_simuhome.json" \
    && log "Full-stack QAT eval DONE" || log "Full-stack QAT eval FAIL"
fi

# ============================================================
# 3. WSQ NF4 eval (quant already done, just eval)
# ============================================================
WSQ_OUT=/home/wangsf/maosw/used/model/llama3.1_8b_instruct_atomic_nf4_full
log "=== WSQ NF4 eval ==="
if [ -d "$WSQ_OUT" ] && [ ! -f "$RESULTS/llama_wsq_nf4_simuhome.json" ]; then
  log "Running WSQ NF4 SimuHome..."
  $PY scripts/eval_cross_model_simuhome.py \
    --model "$WSQ_OUT" --data-path "$DATA" \
    --max-samples-per-level 30 \
    --output "$RESULTS/llama_wsq_nf4_simuhome.json" \
    && log "WSQ NF4 eval DONE" || log "WSQ NF4 eval FAIL"
fi

# ============================================================
# Summary
# ============================================================
log "=== SUPPLEMENT EXPERIMENTS COMPLETE ==="
ls -la "$RESULTS/"
