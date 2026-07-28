#!/bin/bash
# Create Gemma fake-quant models with delta on GPU 1 (parallel with Llama on GPU 0)
set +e
cd /home/wangsf/maosw/quant_agent

PY="/home/wangsf/.conda/envs/quant_agent/bin/python"
OUTDIR="results/cross_model_bench"
mkdir -p "$OUTDIR"

GEMMA_FP16="/home/wangsf/maosw/used/model/gemma2_9B"
GEMMA_MERGED_2="/home/wangsf/maosw/used/model/gemma2_9B_wsq2_rotvq_qat"
GEMMA_MERGED_3="/home/wangsf/maosw/used/model/gemma2_9B_wsq3_rotvq_qat"
GEMMA_FQ2_2="/home/wangsf/maosw/used/model/gemma2_9B_wsq2_rotvq_qat_fq2"
GEMMA_FQ2_3="/home/wangsf/maosw/used/model/gemma2_9B_wsq3_rotvq_qat_fq2"

echo "============================================"
echo "[$(date +%H:%M:%S)] Starting Gemma FQ+Delta on GPU 1"
echo "============================================"

# Gemma@2 fq2 (2-bit, d=8)
echo "[$(date +%H:%M:%S)] Creating Gemma@2 fq+delta (2-bit, d=8)..."
CUDA_VISIBLE_DEVICES=1 $PY scripts/make_fq_with_delta.py \
    --model "$GEMMA_FP16" \
    --delta-model "$GEMMA_MERGED_2" \
    --bits 2 --vq-dim 8 \
    --group-size 128 \
    --output-dir "$GEMMA_FQ2_2" \
    2>&1 | tee "$OUTDIR/gemma_fq2_2_make.log"
echo "[$(date +%H:%M:%S)] Gemma@2 fq+delta done."

echo "[$(date +%H:%M:%S)] Evaluating Gemma@2 fq+delta..."
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_comprehensive_eval.py \
    --model "$GEMMA_FQ2_2" \
    --mode quick --skip-hardware \
    --output "$OUTDIR/gemma_ours2_fq2.json" \
    2>&1 | tee "$OUTDIR/gemma_ours2_fq2.log"
echo "[$(date +%H:%M:%S)] Gemma@2 eval done."

# Gemma@3 fq2 (3-bit, d=5)
echo "[$(date +%H:%M:%S)] Creating Gemma@3 fq+delta (3-bit, d=5)..."
CUDA_VISIBLE_DEVICES=1 $PY scripts/make_fq_with_delta.py \
    --model "$GEMMA_FP16" \
    --delta-model "$GEMMA_MERGED_3" \
    --bits 3 --vq-dim 5 \
    --group-size 128 \
    --output-dir "$GEMMA_FQ2_3" \
    2>&1 | tee "$OUTDIR/gemma_fq2_3_make.log"
echo "[$(date +%H:%M:%S)] Gemma@3 fq+delta done."

echo "[$(date +%H:%M:%S)] Evaluating Gemma@3 fq+delta..."
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_comprehensive_eval.py \
    --model "$GEMMA_FQ2_3" \
    --mode quick --skip-hardware \
    --output "$OUTDIR/gemma_ours3_fq2.json" \
    2>&1 | tee "$OUTDIR/gemma_ours3_fq2.log"
echo "[$(date +%H:%M:%S)] Gemma@3 eval done."

echo "============================================"
echo "[$(date +%H:%M:%S)] All Gemma fq+delta done!"
echo "============================================"

# Print summary
for f in gemma_ours2_fq2 gemma_ours3_fq2; do
    json="$OUTDIR/${f}.json"
    if [ -f "$json" ]; then
        echo "--- $f ---"
        $PY -c "
import json
d = json.load(open('$json'))
ppl = d.get('ppl', {}).get('ppl', 'N/A')
b = d.get('general_bench', {})
print(f'  PPL={ppl:.4f}  MMLU={b.get(\"mmlu\",{}).get(\"mmlu_accuracy\",\"?\")}  MNLI={b.get(\"mnli\",{}).get(\"mnli_accuracy\",\"?\")}  QNLI={b.get(\"qnli\",{}).get(\"qnli_accuracy\",\"?\")}  advGLUE={b.get(\"advglue\",{}).get(\"advglue_accuracy\",\"?\")}  TQA={b.get(\"truthfulqa\",{}).get(\"tqa_mc1\",\"?\")}/{b.get(\"truthfulqa\",{}).get(\"tqa_mc2\",\"?\")}')
" 2>/dev/null || echo "  (parse error)"
    fi
done
