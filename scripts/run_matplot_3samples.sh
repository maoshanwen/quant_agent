#!/bin/bash
# 在3个MatPlot样本(#9, #11, #36)上快速评测FP16、OmniQuant@2、QuIP#@2
# 目的：为论文制作"量化方法×样本"的对比图
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified.yaml
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [matplot-3samp] $*"; }

# 样本ID列表
SAMPLES="9 11 36"

# 方法列表
declare -A MODELS
MODELS[fp16]="/home/wangsf/maosw/used/model/qwen3_14B"
MODELS[omni2]="/home/wangsf/maosw/used/model/qwen3_14B_omni_2bit"

for method in fp16 omni2; do
    M=${MODELS[$method]}
    OUT=results/edge_matplot_3samp/${method}
    mkdir -p "$OUT"
    # 清理workspace
    rm -rf eval/edge_task/results/matplot_workspace/example_{9,11,36} 2>/dev/null

    log "=== $method (model=$M) ==="
    for tid in $SAMPLES; do
        log "  sample #$tid ..."
        $PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" --task matplot --sample-ids "$tid" 2>&1 | tail -3
        # 复制output
        if [ -f "eval/edge_task/results/matplot_workspace/example_${tid}/output.png" ]; then
            cp "eval/edge_task/results/matplot_workspace/example_${tid}/output.png" "$OUT/matplot_${method}_${tid}.png"
            log "  sample #$tid: output.png saved"
        else
            log "  sample #$tid: no output.png"
        fi
        if [ -f "eval/edge_task/results/matplot_workspace/example_${tid}/code.py" ]; then
            cp "eval/edge_task/results/matplot_workspace/example_${tid}/code.py" "$OUT/matplot_${method}_${tid}_code.py"
        fi
    done
    # 复制结果json
    cp eval/edge_task/results/matplot_results.json "$OUT/" 2>/dev/null
    log "$method done"
done

log "=== ALL DONE ==="
ls -la results/edge_matplot_3samp/*/*.png 2>/dev/null
