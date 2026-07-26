#!/bin/bash
# 重跑 v1/v2 旗舰版在 #9/#11/#36 上的 matplot 生成，保存 output.png/gt/code/stderr
# 用于论文附录 F.3 方法×样本组合图
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified.yaml
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [rerun-v1v2] $*"; }

declare -A MODELS
MODELS[v2]=/home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_v2_fq
MODELS[v1]=/home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_fq
SAMPLES="9 11 36"

for method in v2 v1; do
    M=${MODELS[$method]}
    OUT=results/edge_matplot_3samp/$method
    mkdir -p "$OUT"
    log "=== $method (model=$M) ==="
    for tid in $SAMPLES; do
        log "  sample #$tid ..."
        rm -rf eval/edge_task/results/matplot_workspace/example_$tid 2>/dev/null
        $PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" --task matplot --sample-ids "$tid" 2>&1 | tail -3
        WS=eval/edge_task/results/matplot_workspace/example_$tid
        if [ -f "$WS/output.png" ]; then
            cp "$WS/output.png" "$OUT/matplot_${method}_${tid}_output.png"
            log "  #$tid output.png saved"
        else
            log "  #$tid no output.png (exec failed)"
        fi
        [ -f "$WS/ground_truth.png" ] && cp "$WS/ground_truth.png" "$OUT/matplot_${method}_${tid}_gt.png"
        [ -f "$WS/code.py" ] && cp "$WS/code.py" "$OUT/matplot_${method}_${tid}_code.py"
        [ -f "$WS/stderr.txt" ] && cp "$WS/stderr.txt" "$OUT/matplot_${method}_${tid}_stderr.txt"
        [ -f "$WS/response.txt" ] && cp "$WS/response.txt" "$OUT/matplot_${method}_${tid}_response.txt"
    done
done
log "=== v1/v2 ALL DONE ==="
ls -la results/edge_matplot_3samp/v2/*.png results/edge_matplot_3samp/v1/*.png 2>/dev/null
