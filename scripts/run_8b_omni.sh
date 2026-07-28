#!/bin/bash
# Qwen3-8B OmniQuant baseline: 量化(4/3/2-bit) + 通用评测 + 端测评测
# 等WSQ全栈队列跑完后自动启动
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc
# OmniQuant需要单独的conda环境
export HF_ENDPOINT=https://hf-mirror.com
OMNI_ENV=/home/wangsf/.conda/envs/bl_omni
OMNI_PY=$OMNI_ENV/bin/python
cd /home/wangsf/maosw/quant_agent/baselines/OmniQuant

# quant_agent环境用于评测
source ~/.bashrc; conda activate quant_agent
QA_PY=/home/wangsf/.conda/envs/quant_agent/bin/python
cd /home/wangsf/maosw/quant_agent

M=/home/wangsf/maosw/used/model
BASE=$M/qwen3_8B
RES=results/qwen3_8b
CFG=eval/edge_task/config_stratified.yaml
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# 等WSQ全栈队列跑完
while pgrep -f "run_8b_fullstack_qat" >/dev/null 2>&1; do
  log "fullstack queue still running, waiting..."
  sleep 120
done
log "fullstack queue finished, starting OmniQuant 8B"

run_omni() {
  local BITS=$1
  local OMNI_MODEL=$M/qwen3_8B_omni_${BITS}bit
  local TAG=omni${BITS}

  # 跳过已存在的模型
  if [ -d "$OMNI_MODEL" ] && [ -f "$OMNI_MODEL/config.json" ]; then
    log "[$TAG] model exists, skip quantization"
  else
    log "[$TAG] OmniQuant量化 (bits=$BITS)"
    cd /home/wangsf/maosw/quant_agent/baselines/OmniQuant
    CUDA_VISIBLE_DEVICES=0 $OMNI_PY main.py --model "$BASE" --net Qwen3-8b \
      --epochs 20 --wbits "$BITS" --abits 16 --lwc --nsamples 128 \
      --output_dir "./log/8b_omni-${BITS}bit" --save_dir "$OMNI_MODEL" \
      && log "[$TAG] quant OK" || { log "[$TAG] quant FAIL"; return 1; }
    cd /home/wangsf/maosw/quant_agent
  fi

  # 通用评测
  log "[$TAG] 通用评测"
  $QA_PY scripts/run_comprehensive_eval.py --model "$OMNI_MODEL" --mode full $NE \
      --display-name "qwen3_8B_${TAG}" --output $RES/${TAG}_full_eval.json \
    && log "[$TAG] general eval OK" || log "[$TAG] general eval FAIL"

  # 端测评测
  log "[$TAG] 端测评测"
  $QA_PY eval/edge_task/run_eval.py --config "$CFG" \
      --model-path "$OMNI_MODEL" --output-dir /tmp/edge_${TAG} \
      > $RES/log_${TAG}_edge.txt 2>&1
  mkdir -p $RES/edge_${TAG}
  cp /tmp/edge_${TAG}/*.json $RES/edge_${TAG}/ 2>/dev/null && log "[$TAG] edge OK" || log "[$TAG] edge: no results"

  log "[$TAG] ALL DONE"
}

run_omni 4
run_omni 3
run_omni 2

log "=== OmniQuant 8B ALL DONE ==="
