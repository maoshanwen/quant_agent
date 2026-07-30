#!/bin/bash
# Gemma 2 9B SimuHome 分层评测 — FP16 / 2-bit / 3-bit 并行
# 4×A100, 每个模型占 1 张卡
set -u

MAOSW=/home/wangsf/maosw
QA=/home/wangsf/maosw/quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
RES=$QA/results/gemma2_9b_edge
mkdir -p $RES

log(){ echo "[$(date '+%m-%d %H:%M:%S')] [gemma-edge] $*"; }

cd $QA

# ---- FP16 (GPU 0) ----
(
  export CUDA_VISIBLE_DEVICES=0
  log "=== Gemma2 9B FP16 SimuHome (GPU0) ==="
  $PY eval/edge_task/run_eval.py \
      --config eval/edge_task/config_stratified.yaml \
      --model-path $MAOSW/used/model/gemma2_9B \
      --task simuhome \
      2>&1 | tee $RES/fp16_simuhome.log
  cp eval/edge_task/results/*.json $RES/fp16_simuhome.json 2>/dev/null
  log "FP16 done"
) &

# ---- 2-bit WSQ (GPU 1) ----
(
  export CUDA_VISIBLE_DEVICES=1
  log "=== Gemma2 9B 2-bit WSQ SimuHome (GPU1) ==="
  $PY eval/edge_task/run_eval.py \
      --config eval/edge_task/config_stratified.yaml \
      --model-path $MAOSW/used/model/gemma2_9B_wsq2_rotvq_qat_fq2 \
      --task simuhome \
      2>&1 | tee $RES/wsq2_simuhome.log
  cp eval/edge_task/results/*.json $RES/wsq2_simuhome.json 2>/dev/null
  log "2-bit done"
) &

# ---- 3-bit WSQ (GPU 2) ----
(
  export CUDA_VISIBLE_DEVICES=2
  log "=== Gemma2 9B 3-bit WSQ SimuHome (GPU2) ==="
  $PY eval/edge_task/run_eval.py \
      --config eval/edge_task/config_stratified.yaml \
      --model-path $MAOSW/used/model/gemma2_9B_wsq3_rotvq_qat_fq2 \
      --task simuhome \
      2>&1 | tee $RES/wsq3_simuhome.log
  cp eval/edge_task/results/*.json $RES/wsq3_simuhome.json 2>/dev/null
  log "3-bit done"
) &

wait
log "=== ALL GEMMA EDGE DONE ==="
