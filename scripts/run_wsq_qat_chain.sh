#!/bin/bash
# Serial chain: WSQ LoRA-QAT for 2bit then 3bit, one 14B job at a time.
# Each step: train (general+task) -> save merged -> general-only eval.
set -u
cd /home/wangsf/maosw/quant_agent
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [wsq-qat-chain] $*"; }
for B in 2 3; do
  log "=== START WSQ ${B}bit QAT ==="
  bash scripts/run_wsq_qat_full.sh "$B" || log "WSQ ${B}bit chain step FAILED (continuing)"
done
log "=== WSQ QAT 2/3 CHAIN DONE ==="
