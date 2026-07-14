#!/bin/bash
# Serial chain: re-quantize + eval the QAT merged models for 2bit then 3bit.
# Run AFTER run_wsq_qat_chain.sh has produced qwen3_14B_wsq{2,3}_qat.
set -u
cd /home/wangsf/maosw/quant_agent
log(){ echo "[$(date '+%m-%d %H:%M:%S')] [wsq-qat-requant-chain] $*"; }
for B in 2 3; do
  log "=== START requant WSQ ${B}bit ==="
  bash scripts/run_wsq_qat_requant.sh "$B" || log "WSQ ${B}bit requant step FAILED (continuing)"
done
log "=== WSQ QAT REQUANT 2/3 CHAIN DONE ==="
