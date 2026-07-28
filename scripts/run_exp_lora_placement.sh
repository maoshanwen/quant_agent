#!/bin/bash
# E-P5 LoRA placement ablation orchestrator (run on n1 under nohup).
# Step 1: diagnosis on GPU0 -> results/exp_lora_placement/diagnosis.json
# Step 2: 3 arms in parallel on GPU0/1/2
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
PY=/home/wangsf/.conda/envs/quant_agent/bin/python

BASE=/home/wangsf/maosw/used/model/qwen3_14B
OUT=results/exp_lora_placement
mkdir -p "$OUT"
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [exp_lora_placement] $*"; }

log "=== Step 1: diagnosis (GPU0) ==="
if [ -f "$OUT/diagnosis.json" ]; then
    log "diagnosis.json exists — skip"
else
    CUDA_VISIBLE_DEVICES=0 $PY scripts/exp_lora_placement.py \
        --mode diagnose --model "$BASE" --bits 2 --vq-dim 8 \
        > "$OUT/log_diagnose.txt" 2>&1 \
      || { log "DIAGNOSE FAIL — see $OUT/log_diagnose.txt"; exit 1; }
    log "diagnosis OK"
fi

log "=== Step 2: 3 arms in parallel (GPU0/1/2) ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/exp_lora_placement.py \
    --mode train --arm jump --model "$BASE" --bits 2 --vq-dim 8 \
    > "$OUT/log_jump.txt" 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/exp_lora_placement.py \
    --mode train --arm random --model "$BASE" --bits 2 --vq-dim 8 \
    > "$OUT/log_random.txt" 2>&1 &
P2=$!
CUDA_VISIBLE_DEVICES=2 $PY scripts/exp_lora_placement.py \
    --mode train --arm all --model "$BASE" --bits 2 --vq-dim 8 \
    > "$OUT/log_all.txt" 2>&1 &
P3=$!

wait $P1 && log "arm jump OK"   || log "arm jump FAIL"
wait $P2 && log "arm random OK" || log "arm random FAIL"
wait $P3 && log "arm all OK"    || log "arm all FAIL"

log "=== summary ==="
for f in "$OUT"/arm_*.json "$OUT"/diagnosis.json; do
    [ -f "$f" ] && log "$f: $($PY -c "
import json;d=json.load(open('$f'))
print({k:d.get(k) for k in ('arm','n_allowed','ppl_post','ppl_static','jump_layers') if k in d})")"
done
log "=== ALL DONE ==="
