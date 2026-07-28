#!/bin/bash
# Qwen3-8B edge task eval queue
# Waits for current wsq3 edge to finish, then runs wsq4, awq4, wsq2 edge sequentially.
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
CFG=eval/edge_task/config_stratified.yaml
RES=results/qwen3_8b

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# 0. Kill redundant wsq3 non-fq general eval (process 4120) to free resources
kill 4120 2>/dev/null && log "killed redundant wsq3 non-fq general eval (PID 4120)" || log "PID 4120 not found (already gone)"

# 1. Wait for wsq3 edge eval to finish (only match the python process, not bash wrapper)
while pgrep -f "python.*run_eval.py.*wsq3_fq" >/dev/null 2>&1; do
  log "wsq3 edge eval still running, waiting..."
  sleep 120
done
log "wsq3 edge eval finished (or never started)"
# Copy wsq3 edge results
mkdir -p $RES/edge_wsq3
cp /tmp/edge_wsq3/*.json $RES/edge_wsq3/ 2>/dev/null && log "wsq3 edge results copied -> $RES/edge_wsq3/" || log "wsq3 edge: no results in /tmp/edge_wsq3/"

# 2. WSQ 4-bit edge
log "=== WSQ 4-bit edge eval ==="
$PY eval/edge_task/run_eval.py --config "$CFG" \
    --model-path /home/wangsf/maosw/used/model/qwen3_8B_wsq4_fq \
    --output-dir /tmp/edge_wsq4 \
    > $RES/log_wsq4_edge_v2.txt 2>&1
mkdir -p $RES/edge_wsq4
cp /tmp/edge_wsq4/*.json $RES/edge_wsq4/ 2>/dev/null && log "wsq4 edge OK -> $RES/edge_wsq4/" || log "wsq4 edge: no results"

# 3. AWQ 4-bit edge
log "=== AWQ 4-bit edge eval ==="
$PY eval/edge_task/run_eval.py --config "$CFG" \
    --model-path /home/wangsf/maosw/used/model/qwen3_8B_awq_w4g128 \
    --output-dir /tmp/edge_awq4 \
    > $RES/log_awq4_edge_v3.txt 2>&1
mkdir -p $RES/edge_awq4
cp /tmp/edge_awq4/*.json $RES/edge_awq4/ 2>/dev/null && log "awq4 edge OK -> $RES/edge_awq4/" || log "awq4 edge: no results"

# 4. WSQ 2-bit edge
log "=== WSQ 2-bit edge eval ==="
$PY eval/edge_task/run_eval.py --config "$CFG" \
    --model-path /home/wangsf/maosw/used/model/qwen3_8B_wsq2_fq \
    --output-dir /tmp/edge_wsq2 \
    > $RES/log_wsq2_edge.txt 2>&1
mkdir -p $RES/edge_wsq2
cp /tmp/edge_wsq2/*.json $RES/edge_wsq2/ 2>/dev/null && log "wsq2 edge OK -> $RES/edge_wsq2/" || log "wsq2 edge: no results"

log "=== 8B EDGE QUEUE ALL DONE ==="
