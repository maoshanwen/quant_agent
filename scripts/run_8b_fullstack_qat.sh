#!/bin/bash
# Qwen3-8B 全栈 WSQ+Rot+VQ+QAT pipeline
# 依次运行 4-bit(d=4) → 3-bit(d=5) → 2-bit(d=8)
# 每个bit: QAT训练 → 重量化 → 通用评测 → 端测评测
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
BASE=/home/wangsf/maosw/used/model/qwen3_8B
RES=results/qwen3_8b
CFG=eval/edge_task/config_stratified.yaml
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
FP16_EDGE=$RES/edge_fp16
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

run_bit() {
  local BITS=$1 VQD=$2
  local TAG=wsq${BITS}_rotvq${VQD}_qat
  local MERGED=/home/wangsf/maosw/used/model/qwen3_8B_${TAG}_merged
  local DEPLOY=/home/wangsf/maosw/used/model/qwen3_8B_${TAG}_fq

  log "=== [$TAG] QAT训练 (bits=$BITS d=$VQD, stages=general,simuhome,matplot,chinatravel) ==="
  $PY scripts/run_wsq_qat.py --model "$BASE" --bits "$BITS" --rot-vq --vq-dim "$VQD" \
      --stages general,simuhome,matplot,chinatravel \
      --general-samples 2000 --task-samples 500 \
      --epochs 1.0 --max-seq-len 2048 \
      --matplot-fp16-results "$FP16_EDGE/matplot_results.json" \
      --chinatravel-fp16-results "$FP16_EDGE/chinatravel_results.json" \
      --save-merged "$MERGED" \
      --result-file $RES/${TAG}_ppl.json \
    && log "[$TAG] QAT OK -> $MERGED" || { log "[$TAG] QAT FAIL"; return 1; }

  log "=== [$TAG] 重量化 -> fake-quant deploy ==="
  $PY scripts/make_wsq_rot_vq_fakequant.py --model "$MERGED" --bits "$BITS" --vq-dim "$VQD" \
      --output-dir "$DEPLOY" \
    && log "[$TAG] requant OK -> $DEPLOY" || { log "[$TAG] requant FAIL"; return 1; }

  log "=== [$TAG] 通用评测 ==="
  $PY scripts/run_comprehensive_eval.py --model "$DEPLOY" --mode full $NE \
      --display-name "qwen3_8B_${TAG}" --output $RES/${TAG}_full_eval.json \
    && log "[$TAG] general eval OK" || log "[$TAG] general eval FAIL"

  log "=== [$TAG] 端测评测 ==="
  $PY eval/edge_task/run_eval.py --config "$CFG" \
      --model-path "$DEPLOY" --output-dir /tmp/edge_${TAG} \
      > $RES/log_${TAG}_edge.txt 2>&1
  mkdir -p $RES/edge_${TAG}
  cp /tmp/edge_${TAG}/*.json $RES/edge_${TAG}/ 2>/dev/null && log "[$TAG] edge OK" || log "[$TAG] edge: no results"

  log "=== [$TAG] ALL DONE ==="
}

# 依次运行 4-bit, 3-bit, 2-bit
run_bit 4 4
run_bit 3 5
run_bit 2 8

log "=== 8B FULLSTACK QUEUE ALL DONE ==="
