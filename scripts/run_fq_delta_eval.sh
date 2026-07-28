#!/bin/bash
# Create fake-quant models with correct LoRA delta and evaluate
# Uses make_fq_with_delta.py: fake_quant(W) + LoRA (correct codebook from W)
set +e
cd /home/wangsf/maosw/quant_agent

PY="/home/wangsf/.conda/envs/quant_agent/bin/python"
OUTDIR="results/cross_model_bench"
mkdir -p "$OUTDIR"

# ═══ Model paths ═══
LLAMA_FP16="/home/wangsf/maosw/used/model/llama3.1_8b_instruct"
LLAMA_MERGED_3="/home/wangsf/maosw/used/model/llama3.1_8b_wsq3_rotvq_qat"
LLAMA_MERGED_2="/home/wangsf/maosw/used/model/llama3.1_8b_wsq2_rotvq_qat"
GEMMA_FP16="/home/wangsf/maosw/used/model/gemma2_9B"
GEMMA_MERGED_2="/home/wangsf/maosw/used/model/gemma2_9B_wsq2_rotvq_qat"
GEMMA_MERGED_3="/home/wangsf/maosw/used/model/gemma2_9B_wsq3_rotvq_qat"

LLAMA_FQ2_3="/home/wangsf/maosw/used/model/llama3.1_8b_wsq3_rotvq_qat_fq2"
LLAMA_FQ2_2="/home/wangsf/maosw/used/model/llama3.1_8b_wsq2_rotvq_qat_fq2"
GEMMA_FQ2_2="/home/wangsf/maosw/used/model/gemma2_9B_wsq2_rotvq_qat_fq2"
GEMMA_FQ2_3="/home/wangsf/maosw/used/model/gemma2_9B_wsq3_rotvq_qat_fq2"

echo "============================================"
echo "[$(date +%H:%M:%S)] Starting FQ+Delta creation + evaluation"
echo "============================================"

# ═══ Phase 1: Llama (GPU 0) ═══

# Llama@3 fq2
echo "[$(date +%H:%M:%S)] Creating Llama@3 fq+delta (3-bit, d=5)..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/make_fq_with_delta.py \
    --model "$LLAMA_FP16" \
    --delta-model "$LLAMA_MERGED_3" \
    --bits 3 --vq-dim 5 \
    --group-size 128 \
    --output-dir "$LLAMA_FQ2_3" \
    2>&1 | tee "$OUTDIR/llama_fq2_3_make.log"
echo "[$(date +%H:%M:%S)] Llama@3 fq+delta done."

# Evaluate Llama@3 fq2
echo "[$(date +%H:%M:%S)] Evaluating Llama@3 fq+delta..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$LLAMA_FQ2_3" \
    --mode quick --skip-hardware \
    --output "$OUTDIR/llama_ours3_fq2.json" \
    2>&1 | tee "$OUTDIR/llama_ours3_fq2.log"
echo "[$(date +%H:%M:%S)] Llama@3 eval done."

# Llama@2 fq2
echo "[$(date +%H:%M:%S)] Creating Llama@2 fq+delta (2-bit, d=8)..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/make_fq_with_delta.py \
    --model "$LLAMA_FP16" \
    --delta-model "$LLAMA_MERGED_2" \
    --bits 2 --vq-dim 8 \
    --group-size 128 \
    --output-dir "$LLAMA_FQ2_2" \
    2>&1 | tee "$OUTDIR/llama_fq2_2_make.log"
echo "[$(date +%H:%M:%S)] Llama@2 fq+delta done."

# Evaluate Llama@2 fq2
echo "[$(date +%H:%M:%S)] Evaluating Llama@2 fq+delta..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$LLAMA_FQ2_2" \
    --mode quick --skip-hardware \
    --output "$OUTDIR/llama_ours2_fq2.json" \
    2>&1 | tee "$OUTDIR/llama_ours2_fq2.log"
echo "[$(date +%H:%M:%S)] Llama@2 eval done."

# ═══ Phase 2: Gemma (GPU 0, after Llama) ═══

# Gemma@2 fq2 (merged model already exists)
echo "[$(date +%H:%M:%S)] Creating Gemma@2 fq+delta (2-bit, d=8)..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/make_fq_with_delta.py \
    --model "$GEMMA_FP16" \
    --delta-model "$GEMMA_MERGED_2" \
    --bits 2 --vq-dim 8 \
    --group-size 128 \
    --output-dir "$GEMMA_FQ2_2" \
    2>&1 | tee "$OUTDIR/gemma_fq2_2_make.log"
echo "[$(date +%H:%M:%S)] Gemma@2 fq+delta done."

# Evaluate Gemma@2 fq2
echo "[$(date +%H:%M:%S)] Evaluating Gemma@2 fq+delta..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$GEMMA_FQ2_2" \
    --mode quick --skip-hardware \
    --output "$OUTDIR/gemma_ours2_fq2.json" \
    2>&1 | tee "$OUTDIR/gemma_ours2_fq2.log"
echo "[$(date +%H:%M:%S)] Gemma@2 eval done."

# Gemma@3 fq2 (wait for QAT to finish)
echo "[$(date +%H:%M:%S)] Waiting for Gemma@3 QAT merged model..."
while [ ! -d "$GEMMA_MERGED_3" ]; do
    sleep 30
done
sleep 60  # Wait for QAT to finish writing
echo "[$(date +%H:%M:%S)] Gemma@3 merged model found! Creating fq+delta..."

CUDA_VISIBLE_DEVICES=0 $PY scripts/make_fq_with_delta.py \
    --model "$GEMMA_FP16" \
    --delta-model "$GEMMA_MERGED_3" \
    --bits 3 --vq-dim 5 \
    --group-size 128 \
    --output-dir "$GEMMA_FQ2_3" \
    2>&1 | tee "$OUTDIR/gemma_fq2_3_make.log"
echo "[$(date +%H:%M:%S)] Gemma@3 fq+delta done."

# Evaluate Gemma@3 fq2
echo "[$(date +%H:%M:%S)] Evaluating Gemma@3 fq+delta..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$GEMMA_FQ2_3" \
    --mode quick --skip-hardware \
    --output "$OUTDIR/gemma_ours3_fq2.json" \
    2>&1 | tee "$OUTDIR/gemma_ours3_fq2.log"
echo "[$(date +%H:%M:%S)] Gemma@3 eval done."

echo "============================================"
echo "[$(date +%H:%M:%S)] All fq+delta models created and evaluated!"
echo "============================================"

# Print summary
echo ""
echo "=== RESULTS SUMMARY ==="
for f in llama_ours3_fq2 llama_ours2_fq2 gemma_ours2_fq2 gemma_ours3_fq2; do
    json="$OUTDIR/${f}.json"
    if [ -f "$json" ]; then
        echo "--- $f ---"
        $PY -c "
import json
d = json.load(open('$json'))
ppl = d.get('ppl', {}).get('ppl', 'N/A')
b = d.get('general_bench', {})
mmlu = b.get('mmlu', {}).get('mmlu_accuracy', 'N/A')
mnli = b.get('mnli', {}).get('mnli_accuracy', 'N/A')
qnli = b.get('qnli', {}).get('qnli_accuracy', 'N/A')
adv = b.get('advglue', {}).get('advglue_accuracy', 'N/A')
tqa1 = b.get('truthfulqa', {}).get('tqa_mc1', 'N/A')
tqa2 = b.get('truthfulqa', {}).get('tqa_mc2', 'N/A')
print(f'  PPL={ppl:.4f}  MMLU={mmlu}  MNLI={mnli}  QNLI={qnli}  advGLUE={adv}  TQA={tqa1}/{tqa2}')
" 2>/dev/null || echo "  (parse error)"
    fi
done
