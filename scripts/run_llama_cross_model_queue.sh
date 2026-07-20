#!/bin/bash
# Llama 3.1 8B 全套量化 + SimuHome 分层评测队列
# 在 n2 上串行执行，GPU0
# 目标: 对齐 Table 1 的跨模型对比
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
OMNI_PY=/home/wangsf/.conda/envs/bl_omni/bin/python
QUIP_ENV=/home/wangsf/.conda/envs/bl_quip

MODEL=/home/wangsf/maosw/used/model/llama3.1_8b_instruct
DATA=eval/edge_task/SimuHome/data/benchmark
CFG=eval/edge_task/config_stratified.yaml
RESULTS=results/cross_model_llama

mkdir -p "$RESULTS"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# ============================================================
# 0. FP16 baseline (已有, 直接复用)
# ============================================================
log "=== FP16 baseline (已有) ==="
if [ -f "$RESULTS/llama_fp16_simuhome.json" ]; then
  log "FP16 already done"
else
  log "Running FP16 SimuHome stratified..."
  $PY scripts/eval_cross_model_simuhome.py \
    --model "$MODEL" --data-path "$DATA" \
    --max-samples-per-level 30 \
    --output "$RESULTS/llama_fp16_simuhome.json" \
    && log "FP16 DONE" || log "FP16 FAIL"
fi

# ============================================================
# 1. AWQ W4G128 (已有, 直接评测)
# ============================================================
AWQ=/home/wangsf/maosw/used/model/llama3.1_8b_instruct_awq_w4g128
log "=== AWQ W4G128 ==="
if [ -f "$RESULTS/llama_awq_w4g128_simuhome.json" ]; then
  log "AWQ already done"
else
  log "Running AWQ SimuHome stratified..."
  $PY scripts/eval_cross_model_simuhome.py \
    --model "$AWQ" --data-path "$DATA" \
    --max-samples-per-level 30 \
    --output "$RESULTS/llama_awq_w4g128_simuhome.json" \
    && log "AWQ DONE" || log "AWQ FAIL"
fi

# ============================================================
# 2. WSQ NF4 (4-bit, Lloyd-Max)
# ============================================================
WSQ_OUT=/home/wangsf/maosw/used/model/llama3.1_8b_instruct_atomic_nf4_full
log "=== WSQ NF4 4-bit ==="
if [ ! -d "$WSQ_OUT" ]; then
  log "Quantizing Llama with WSQ NF4..."
  $PY scripts/run_nf4_quant.py --model "$MODEL" --skip-eval \
    && log "WSQ NF4 quant DONE" || log "WSQ NF4 quant FAIL"
fi
if [ -d "$WSQ_OUT" ] && [ ! -f "$RESULTS/llama_wsq_nf4_simuhome.json" ]; then
  log "Running WSQ NF4 SimuHome..."
  $PY scripts/eval_cross_model_simuhome.py \
    --model "$WSQ_OUT" --data-path "$DATA" \
    --max-samples-per-level 30 \
    --output "$RESULTS/llama_wsq_nf4_simuhome.json" \
    && log "WSQ NF4 DONE" || log "WSQ NF4 FAIL"
fi

# ============================================================
# 3. OmniQuant @4/@3/@2 bit
# ============================================================
OMNI_BASE=/home/wangsf/maosw/quant_agent/baselines/OmniQuant
for BITS in 4 3 2; do
  OMNI_OUT=/home/wangsf/maosw/used/model/llama3.1_8b_omni_${BITS}bit
  log "=== OmniQuant ${BITS}-bit ==="
  
  if [ ! -d "$OMNI_OUT" ]; then
    log "Quantizing Llama with OmniQuant ${BITS}-bit..."
    cd "$OMNI_BASE"
    CUDA_VISIBLE_DEVICES=0 "$OMNI_PY" main.py \
      --model "$MODEL" --net "llama-8b" \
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
      && log "OmniQuant ${BITS}-bit DONE" || log "OmniQuant ${BITS}-bit FAIL"
  fi
done

# ============================================================
# 4. Full-stack WSQ+Rot+VQ+QAT @2-bit (d=8)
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
    --output-dir "$FULL_STACK_OUT" \
    && log "Full-stack QAT DONE" || log "Full-stack QAT FAIL"
fi
if [ -d "$FULL_STACK_OUT" ] && [ ! -f "$RESULTS/llama_fullstack_qat_simuhome.json" ]; then
  log "Running full-stack QAT SimuHome..."
  $PY scripts/eval_cross_model_simuhome.py \
    --model "$FULL_STACK_OUT" --data-path "$DATA" \
    --max-samples-per-level 30 \
    --output "$RESULTS/llama_fullstack_qat_simuhome.json" \
    && log "Full-stack QAT DONE" || log "Full-stack QAT FAIL"
fi

# ============================================================
# 5. Summary
# ============================================================
log "=== ALL LLAMA CROSS-MODEL EXPERIMENTS COMPLETE ==="
log "Results in: $RESULTS/"
ls -la "$RESULTS/"
