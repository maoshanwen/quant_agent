#!/bin/bash
# ==============================================================
# Qwen3-8B 综合实验脚本 — 替换 Qwen3-14B 用于 WSQ 论文
#
# 实验内容:
#   1. FP16 基线: 通用基准 + 端测任务(分层)
#   2. WSQ 4-bit: 量化 + 通用基准 + 端测任务(分层)
#   3. AWQ 4-bit: 量化 + 通用基准 + 端测任务(分层)
#   4. WSQ 3-bit: 量化 + 通用基准 + 端测任务(分层)
#   5. WSQ 2-bit: 量化 + 通用基准 + 端测任务(分层)
#   6. OmniQuant 4/3/2-bit: 量化 + 通用基准 + 端测任务(分层)
#   7. QuIP# 4-bit: 量化 + 通用基准 + 端测任务(分层)  [如可用]
#
# 用法:
#   bash scripts/run_qwen3_8b_experiments.sh [stage]
#   stage: fp16 | wsq4 | awq4 | wsq3 | wsq2 | omni | quip | all (默认 all)
# ==============================================================
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
export PYTHONUNBUFFERED=1

# ---- 路径 ----
MODEL=/home/wangsf/maosw/used/model/qwen3_8B
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
CFG=eval/edge_task/config_stratified.yaml
RESULTS=results/qwen3_8b
EDGE_TMP=eval/edge_task/results

mkdir -p "$RESULTS"

log(){ echo "[$(date '+%m-%d %H:%M:%S')] [qwen3-8b] $*"; }

# ---- 通用函数 ----
run_general_eval() {
    local model_path="$1"
    local name="$2"
    local outfile="$3"
    log "=== general eval: $name ==="
    $PY scripts/run_comprehensive_eval.py --model "$model_path" --mode full $NE \
        --display-name "$name" --output "$outfile" \
        && log "$name general OK -> $outfile" || log "$name general FAIL"
}

run_edge_eval() {
    local model_path="$1"
    local name="$2"
    local outdir="$RESULTS/edge_${name}"
    log "=== stratified edge: $name ==="
    rm -f "$EDGE_TMP"/*.json 2>/dev/null
    $PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$model_path" \
        --output-dir "$EDGE_TMP" \
        && { mkdir -p "$outdir"; cp "$EDGE_TMP"/*.json "$outdir"/; log "$name edge OK -> $outdir/"; } \
        || log "$name edge FAIL"
}

STAGE="${1:-all}"

# ==============================================================
# 1. FP16 基线
# ==============================================================
if [ "$STAGE" = "fp16" ] || [ "$STAGE" = "all" ]; then
    log "########## STAGE: FP16 baseline ##########"
    run_general_eval "$MODEL" "qwen3_8B_fp16" "$RESULTS/fp16_full_eval.json"
    run_edge_eval   "$MODEL" "fp16"
fi

# ==============================================================
# 2. WSQ 4-bit
# ==============================================================
if [ "$STAGE" = "wsq4" ] || [ "$STAGE" = "all" ]; then
    log "########## STAGE: WSQ 4-bit ##########"
    WSQ4=/home/wangsf/maosw/used/model/qwen3_8B_wsq4
    if [ ! -d "$WSQ4" ]; then
        log "=== WSQ 4-bit quantization ==="
        $PY scripts/run_nf4_quant.py --model "$MODEL" --bits 4 \
            --output-dir "$WSQ4" --skip-eval \
            --result-file "$RESULTS/wsq4_quant.json" \
            && log "WSQ 4-bit quant OK -> $WSQ4" || { log "WSQ 4-bit quant FAIL"; }
    else
        log "WSQ 4-bit already exists, skipping quantization"
    fi
    if [ -d "$WSQ4" ]; then
        run_general_eval "$WSQ4" "qwen3_8B_wsq4" "$RESULTS/wsq4_full_eval.json"
        run_edge_eval   "$WSQ4" "wsq4"
    fi
fi

# ==============================================================
# 3. AWQ 4-bit
# ==============================================================
if [ "$STAGE" = "awq4" ] || [ "$STAGE" = "all" ]; then
    log "########## STAGE: AWQ 4-bit ##########"
    AWQ4=/home/wangsf/maosw/used/model/qwen3_8B_awq_w4g128
    if [ ! -d "$AWQ4" ]; then
        log "=== AWQ 4-bit quantization ==="
        $PY scripts/run_awq_baseline.py --model "$MODEL" --bits 4 --group-size 128 \
            --output "$RESULTS/awq4_baseline.json" \
            && log "AWQ 4-bit quant OK -> $AWQ4" || log "AWQ 4-bit quant FAIL"
    else
        log "AWQ 4-bit already exists, skipping quantization"
    fi
    if [ -d "$AWQ4" ]; then
        run_general_eval "$AWQ4" "qwen3_8B_awq4" "$RESULTS/awq4_full_eval.json"
        run_edge_eval   "$AWQ4" "awq4"
    fi
fi

# ==============================================================
# 4. WSQ 3-bit
# ==============================================================
if [ "$STAGE" = "wsq3" ] || [ "$STAGE" = "all" ]; then
    log "########## STAGE: WSQ 3-bit ##########"
    WSQ3=/home/wangsf/maosw/used/model/qwen3_8B_wsq3
    if [ ! -d "$WSQ3" ]; then
        log "=== WSQ 3-bit quantization ==="
        $PY scripts/run_nf4_quant.py --model "$MODEL" --bits 3 \
            --output-dir "$WSQ3" --skip-eval \
            --result-file "$RESULTS/wsq3_quant.json" \
            && log "WSQ 3-bit quant OK -> $WSQ3" || log "WSQ 3-bit quant FAIL"
    else
        log "WSQ 3-bit already exists, skipping quantization"
    fi
    if [ -d "$WSQ3" ]; then
        run_general_eval "$WSQ3" "qwen3_8B_wsq3" "$RESULTS/wsq3_full_eval.json"
        run_edge_eval   "$WSQ3" "wsq3"
    fi
fi

# ==============================================================
# 5. WSQ 2-bit
# ==============================================================
if [ "$STAGE" = "wsq2" ] || [ "$STAGE" = "all" ]; then
    log "########## STAGE: WSQ 2-bit ##########"
    WSQ2=/home/wangsf/maosw/used/model/qwen3_8B_wsq2
    if [ ! -d "$WSQ2" ]; then
        log "=== WSQ 2-bit quantization ==="
        $PY scripts/run_nf4_quant.py --model "$MODEL" --bits 2 \
            --output-dir "$WSQ2" --skip-eval \
            --result-file "$RESULTS/wsq2_quant.json" \
            && log "WSQ 2-bit quant OK -> $WSQ2" || log "WSQ 2-bit quant FAIL"
    else
        log "WSQ 2-bit already exists, skipping quantization"
    fi
    if [ -d "$WSQ2" ]; then
        run_general_eval "$WSQ2" "qwen3_8B_wsq2" "$RESULTS/wsq2_full_eval.json"
        run_edge_eval   "$WSQ2" "wsq2"
    fi
fi

# ==============================================================
# 6. OmniQuant 4/3/2-bit (需要 bl_omni conda env)
# ==============================================================
if [ "$STAGE" = "omni" ] || [ "$STAGE" = "all" ]; then
    log "########## STAGE: OmniQuant 4/3/2-bit ##########"
    OMNI_PY=/home/wangsf/.conda/envs/bl_omni/bin/python
    OMNI_BASE=/home/wangsf/maosw/quant_agent/baselines/OmniQuant
    for BITS in 4 3 2; do
        OMNI_OUT=/home/wangsf/maosw/used/model/qwen3_8B_omni_${BITS}bit
        if [ ! -d "$OMNI_OUT" ]; then
            log "=== OmniQuant ${BITS}-bit quantization ==="
            # 需要先在 OmniQuant main.py 的 net_choices 中添加 "qwen3-8b"
            cd "$OMNI_BASE"
            CUDA_VISIBLE_DEVICES=0 "$OMNI_PY" main.py \
                --model "$MODEL" --net "qwen3-8b" \
                --epochs 20 --wbits "$BITS" --abits 16 --lwc --nsamples 128 \
                --output_dir "./log/qwen3_8b_omni_${BITS}bit" \
                --save_dir "$OMNI_OUT" \
                && log "OmniQuant ${BITS}-bit quant OK -> $OMNI_OUT" \
                || log "OmniQuant ${BITS}-bit quant FAIL (可能需要添加net_choices)"
            cd /home/wangsf/maosw/quant_agent
        else
            log "OmniQuant ${BITS}-bit already exists, skipping quantization"
        fi
        if [ -d "$OMNI_OUT" ]; then
            run_general_eval "$OMNI_OUT" "qwen3_8B_omni${BITS}" "$RESULTS/omni${BITS}_full_eval.json"
            run_edge_eval   "$OMNI_OUT" "omni${BITS}"
        fi
    done
fi

# ==============================================================
# 7. QuIP# 4-bit (需要 bl_quip conda env)
# ==============================================================
if [ "$STAGE" = "quip" ] || [ "$STAGE" = "all" ]; then
    log "########## STAGE: QuIP# 4-bit ##########"
    QUIP_PY=/home/wangsf/.conda/envs/bl_quip/bin/python
    QUIP_BASE=/home/wangsf/maosw/quant_agent/baselines/quip-sharp
    QUIP_OUT=/home/wangsf/maosw/quant_agent/baselines/quip-sharp/ckpt/qwen3_8b_4bit_pad
    if [ ! -d "$QUIP_OUT" ]; then
        log "=== QuIP# 4-bit quantization ==="
        cd "$QUIP_BASE"
        # QuIP# 量化命令 (需要根据实际脚本调整)
        CUDA_VISIBLE_DEVICES=0 "$QUIP_PY" quantize.py \
            --model "$MODEL" --bits 4 \
            --output "$QUIP_OUT" \
            && log "QuIP# 4-bit quant OK -> $QUIP_OUT" \
            || log "QuIP# 4-bit quant FAIL (需要检查QuIP#脚本参数)"
        cd /home/wangsf/maosw/quant_agent
    else
        log "QuIP# 4-bit already exists, skipping quantization"
    fi
    if [ -d "$QUIP_OUT" ]; then
        run_general_eval "$QUIP_OUT" "qwen3_8B_quip4" "$RESULTS/quip4_full_eval.json"
        run_edge_eval   "$QUIP_OUT" "quip4"
    fi
fi

# ==============================================================
# Summary
# ==============================================================
log "########## ALL EXPERIMENTS COMPLETE ##########"
log "Results directory: $RESULTS/"
ls -la "$RESULTS/" 2>/dev/null
ls -la "$RESULTS/edge_"* 2>/dev/null
log "Done."
