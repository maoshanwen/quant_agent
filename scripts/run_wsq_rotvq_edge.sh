#!/bin/bash
# WSQ full-stack (Rot+VQ+QAT) stratified edge eval — single model, parameterized.
# Usage: run_wsq_rotvq_edge.sh <tag> <model_dirname> [output_dir] [gpu]
#   e.g. n1: run_wsq_rotvq_edge.sh wsq2_rotvq8_qat qwen3_14B_wsq2_rotvq8_qat_fq
#        n2: run_wsq_rotvq_edge.sh wsq3_rotvq5_qat qwen3_14B_wsq3_rotvq5_qat_fq eval/edge_task/results_n2 0
# Offline SimuHome mode, consistent with fp16/awq/paro/quip/omni baselines.
# output_dir isolates temp results + matplot workspace for multi-machine parallel runs.
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=${4:-0}
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified.yaml
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [wsq-fullstack-edge] $*"; }

TAG=$1
M=/home/wangsf/maosw/used/model/$2
TMP=${3:-eval/edge_task/results}
OUT=results/edge_${TAG}

log "=== ${TAG} stratified edge (model=$M, tmp=$TMP, gpu=${4:-0}) ==="
rm -f "$TMP"/*.json 2>/dev/null
$PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" --output-dir "$TMP" && {
    mkdir -p "$OUT"; cp "$TMP"/*.json "$OUT"/;
    log "${TAG} edge OK -> $OUT/"; } \
    || log "${TAG} edge FAIL"
log "=== ${TAG} DONE ==="
#!/bin/bash
# WSQ full-stack (Rot+VQ+QAT) stratified edge eval — best config per bit-width.
# 2-bit d=8 and 3-bit d=5 fake-quant deploy models. Offline SimuHome mode,
# consistent with fp16/awq/paro/quip/omni baselines. Serial to avoid OOM-kill.
# Mirrors scripts/run_omni_edge.sh.
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/wangsf/maosw/quant_agent/eval/edge_task/ChinaTravel:${PYTHONPATH:-}
CFG=eval/edge_task/config_stratified.yaml
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [wsq-fullstack-edge] $*"; }

TAGS=("wsq2_rotvq8_qat" "wsq3_rotvq5_qat")
MODELS=("qwen3_14B_wsq2_rotvq8_qat_fq" "qwen3_14B_wsq3_rotvq5_qat_fq")

for i in "${!TAGS[@]}"; do
  TAG=${TAGS[$i]}
  M=/home/wangsf/maosw/used/model/${MODELS[$i]}
  OUT=results/edge_${TAG}
  log "=== ${TAG} stratified edge (model=$M) ==="
  rm -f eval/edge_task/results/*.json 2>/dev/null
  $PY eval/edge_task/run_eval.py --config "$CFG" --model-path "$M" && {
      mkdir -p "$OUT"; cp eval/edge_task/results/*.json "$OUT"/;
      log "${TAG} edge OK -> $OUT/"; } \
      || log "${TAG} edge FAIL"
done
log "=== ALL WSQ FULLSTACK EDGE DONE ==="
