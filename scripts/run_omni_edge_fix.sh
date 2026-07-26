#!/bin/bash
# OmniQuant 8B 边缘任务评测 — 仅 MatPlot + ChinaTravel (跳过 PPL/General/Hardware)
set -u

MAOSW=/home/wangsf/maosw
RES=$MAOSW/quant_agent/results/qwen3_8b/omni_edge
mkdir -p $RES

log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

QA_PY=/home/wangsf/.conda/envs/quant_agent/bin/python
cd $MAOSW/quant_agent

MATPLOT=$MAOSW/quant_agent/eval/edge_task/MatPlotAgent/benchmark_data
CHINA=$MAOSW/quant_agent/eval/edge_task/eval_stratified/chinatravel

for BITS in 4 3 2; do
    MODEL=$MAOSW/used/model/qwen3_8B_omni_${BITS}bit
    log "=== OmniQuant ${BITS}-bit edge eval (matplot+chinatravel) ==="

    $QA_PY scripts/run_edge_only.py \
        --model "$MODEL" \
        --matplot-data "$MATPLOT" \
        --chinatravel-data "$CHINA" \
        --bits "${BITS}" \
        --output $RES/omni${BITS}bit_edge_fix.json \
        2>&1 | tee $RES/omni${BITS}bit_edge_fix.log

    log "OmniQuant ${BITS}-bit edge done"
done

log "=== ALL DONE ==="
