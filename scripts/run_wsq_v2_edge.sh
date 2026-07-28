#!/bin/bash
# WSQ旗舰版v2 (wsq2_rotvq8_qat_v2_fq) 边缘任务评测
# 三个任务: matplot / chinatravel / simuhome (stratified, offline mode)
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified.yaml
M=/home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_v2_fq
OUT=results/edge_wsq2_rotvq8_qat_v2
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [wsq-v2-edge] $*"; }

mkdir -p "$OUT"
rm -f eval/edge_task/results/*.json 2>/dev/null

log "=== WSQ v2 flagship edge eval START (model=$M) ==="

# 1. MatPlot
log "=== Task 1/3: MatPlot (60 samples) ==="
$PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" --task matplot && {
    cp eval/edge_task/results/matplot*.json "$OUT"/ 2>/dev/null
    log "matplot OK"; } || log "matplot FAIL"

# 2. ChinaTravel
log "=== Task 2/3: ChinaTravel (60 samples) ==="
$PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" --task chinatravel && {
    cp eval/edge_task/results/chinatravel*.json "$OUT"/ 2>/dev/null
    log "chinatravel OK"; } || log "chinatravel FAIL"

# 3. SimuHome (offline mode, no simulator needed)
log "=== Task 3/3: SimuHome (80 samples, offline) ==="
$PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" --task simuhome && {
    cp eval/edge_task/results/simuhome*.json "$OUT"/ 2>/dev/null
    log "simuhome OK"; } || log "simuhome FAIL"

log "=== ALL WSQ v2 EDGE DONE -> $OUT/ ==="
ls -la "$OUT/"
