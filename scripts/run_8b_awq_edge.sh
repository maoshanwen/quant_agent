#!/bin/bash
# 等全栈WSQ跑完后，补跑AWQ 4-bit端测
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
CFG=eval/edge_task/config_stratified.yaml
RES=results/qwen3_8b
AWQ=/home/wangsf/maosw/used/model/qwen3_8B_awq_w4g128
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# 等全栈队列跑完
while pgrep -f "run_8b_fullstack_qat" >/dev/null 2>&1; do
  log "fullstack queue still running, waiting..."
  sleep 120
done
log "fullstack queue finished, starting AWQ edge eval"

log "=== AWQ 4-bit edge eval ==="
$PY eval/edge_task/run_eval.py --config "$CFG" \
    --model-path "$AWQ" \
    --output-dir /tmp/edge_awq4 \
    > $RES/log_awq4_edge_final.txt 2>&1
mkdir -p $RES/edge_awq4
cp /tmp/edge_awq4/*.json $RES/edge_awq4/ 2>/dev/null && log "AWQ edge OK -> $RES/edge_awq4/" || log "AWQ edge: no results"

log "=== AWQ EDGE DONE ==="
