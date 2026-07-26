#!/bin/bash
# OmniQuant 8B 边缘任务评测 (4/3/2-bit)
set -u

MAOSW=/home/wangsf/maosw
RES=$MAOSW/quant_agent/results/qwen3_8b/omni_edge
mkdir -p $RES

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

QA_PY=/home/wangsf/.conda/envs/quant_agent/bin/python
cd $MAOSW/quant_agent

SIMUHOME=$MAOSW/quant_agent/eval/edge_task/SimuHome/data/benchmark
MATPLOT=$MAOSW/quant_agent/eval/edge_task/MatPlotAgent/benchmark_data
CHINA=$MAOSW/quant_agent/eval/edge_task/eval_stratified/chinatravel

for BITS in 4 3 2; do
    MODEL=$MAOSW/used/model/qwen3_8B_omni_${BITS}bit
    log "=== OmniQuant ${BITS}-bit edge eval ==="
    
    $QA_PY scripts/run_comprehensive_eval.py \
        --model "$MODEL" \
        --mode full \
        --simuhome-data "$SIMUHOME" \
        --matplot-data "$MATPLOT" \
        --chinatravel-data "$CHINA" \
        --display-name "Qwen3-8B_OmniQuant_${BITS}bit" \
        --output $RES/omni${BITS}bit_edge.json \
        2>&1 | tee $RES/omni${BITS}bit_edge.log
    
    log "OmniQuant ${BITS}-bit edge done"
done

log "=== ALL DONE ==="
