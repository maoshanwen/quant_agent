#!/bin/bash
# Create fake-quant models from QAT merged models and evaluate them
# This fixes the issue where save_merged saves FP16 weights without fake-quant
# Approach: run make_wsq_rot_vq_fakequant.py on the merged model (FP16+LoRA)
# to get fake_quant(W+LoRA) ≈ fake_quant(W)+LoRA
set +e
cd /home/wangsf/maosw/quant_agent

PY="/home/wangsf/.conda/envs/quant_agent/bin/python"
OUTDIR="results/cross_model_bench"
mkdir -p "$OUTDIR"

# ═══ Model paths ═══
LLAMA_MERGED_3="/home/wangsf/maosw/used/model/llama3.1_8b_wsq3_rotvq_qat"
LLAMA_MERGED_2="/home/wangsf/maosw/used/model/llama3.1_8b_wsq2_rotvq_qat"
GEMMA_MERGED_2="/home/wangsf/maosw/used/model/gemma2_9B_wsq2_rotvq_qat"
GEMMA_MERGED_3="/home/wangsf/maosw/used/model/gemma2_9B_wsq3_rotvq_qat"

LLAMA_FQ_3="/home/wangsf/maosw/used/model/llama3.1_8b_wsq3_rotvq_qat_fq"
LLAMA_FQ_2="/home/wangsf/maosw/used/model/llama3.1_8b_wsq2_rotvq_qat_fq"
GEMMA_FQ_2="/home/wangsf/maosw/used/model/gemma2_9B_wsq2_rotvq_qat_fq"
GEMMA_FQ_3="/home/wangsf/maosw/used/model/gemma2_9B_wsq3_rotvq_qat_fq"

echo "============================================"
echo "[$(date +%H:%M:%S)] Starting fake-quant creation + evaluation"
echo "============================================"

# ═══ Phase 1: Llama fake-quant models (GPU 0) ═══

# Llama@3 _fq
if [ ! -d "$LLAMA_FQ_3" ]; then
    echo "[$(date +%H:%M:%S)] Creating Llama@3 fake-quant (3-bit, d=5)..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/make_wsq_rot_vq_fakequant.py \
        --model "$LLAMA_MERGED_3" \
        --bits 3 --vq-dim 5 \
        --group-size 128 \
        --output-dir "$LLAMA_FQ_3" \
        2>&1 | tee "$OUTDIR/llama_fq3_make.log"
    echo "[$(date +%H:%M:%S)] Llama@3 fake-quant done."
else
    echo "Llama@3 fake-quant already exists, skipping."
fi

# Llama@2 _fq
if [ ! -d "$LLAMA_FQ_2" ]; then
    echo "[$(date +%H:%M:%S)] Creating Llama@2 fake-quant (2-bit, d=8)..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/make_wsq_rot_vq_fakequant.py \
        --model "$LLAMA_MERGED_2" \
        --bits 2 --vq-dim 8 \
        --group-size 128 \
        --output-dir "$LLAMA_FQ_2" \
        2>&1 | tee "$OUTDIR/llama_fq2_make.log"
    echo "[$(date +%H:%M:%S)] Llama@2 fake-quant done."
else
    echo "Llama@2 fake-quant already exists, skipping."
fi

# Evaluate Llama@3 _fq
echo "[$(date +%H:%M:%S)] Evaluating Llama@3 fake-quant..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$LLAMA_FQ_3" \
    --mode quick --skip-hardware \
    --output "$OUTDIR/llama_ours3_fq.json" \
    2>&1 | tee "$OUTDIR/llama_ours3_fq.log"
echo "[$(date +%H:%M:%S)] Llama@3 eval done."

# Evaluate Llama@2 _fq
echo "[$(date +%H:%M:%S)] Evaluating Llama@2 fake-quant..."
CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
    --model "$LLAMA_FQ_2" \
    --mode quick --skip-hardware \
    --output "$OUTDIR/llama_ours2_fq.json" \
    2>&1 | tee "$OUTDIR/llama_ours2_fq.log"
echo "[$(date +%H:%M:%S)] Llama@2 eval done."

# ═══ Phase 2: Wait for Gemma QAT, then create fake-quant + eval ═══

for model_info in "gemma2_9B_wsq2_rotvq_qat:2:8:gemma_ours2_fq" "gemma2_9B_wsq3_rotvq_qat:3:5:gemma_ours3_fq"; do
    IFS=':' read -r model_name bits vq_dim json_name <<< "$model_info"
    merged_path="/home/wangsf/maosw/used/model/$model_name"
    fq_path="${merged_path}_fq"

    echo "[$(date +%H:%M:%S)] Waiting for $model_name QAT to finish..."
    while [ ! -d "$merged_path" ]; do
        sleep 30
    done
    # Also wait for the QAT process to finish writing (check if file is complete)
    sleep 60
    echo "[$(date +%H:%M:%S)] $model_name found! Creating fake-quant..."

    if [ ! -d "$fq_path" ]; then
        CUDA_VISIBLE_DEVICES=0 $PY scripts/make_wsq_rot_vq_fakequant.py \
            --model "$merged_path" \
            --bits $bits --vq-dim $vq_dim \
            --group-size 128 \
            --output-dir "$fq_path" \
            2>&1 | tee "$OUTDIR/${json_name}_make.log"
        echo "[$(date +%H:%M:%S)] $model_name fake-quant done."
    else
        echo "$model_name fake-quant already exists, skipping."
    fi

    echo "[$(date +%H:%M:%S)] Evaluating $model_name fake-quant..."
    CUDA_VISIBLE_DEVICES=0 $PY scripts/run_comprehensive_eval.py \
        --model "$fq_path" \
        --mode quick --skip-hardware \
        --output "$OUTDIR/${json_name}.json" \
        2>&1 | tee "$OUTDIR/${json_name}.log"
    echo "[$(date +%H:%M:%S)] $model_name eval done."
done

echo "============================================"
echo "[$(date +%H:%M:%S)] All fake-quant models created and evaluated!"
echo "============================================"

# Print summary
echo ""
echo "=== RESULTS SUMMARY ==="
for f in llama_ours3_fq llama_ours2_fq gemma_ours2_fq gemma_ours3_fq; do
    json="$OUTDIR/${f}.json"
    if [ -f "$json" ]; then
        echo "--- $f ---"
        $PY -c "
import json
d = json.load(open('$json'))
ppl = d.get('ppl', {}).get('ppl', 'N/A')
bench = d.get('general_bench', {})
mmlu = bench.get('mmlu', {}).get('mmlu_accuracy', 'N/A')
mnli = bench.get('mnli', {}).get('mnli_accuracy', 'N/A')
qnli = bench.get('qnli', {}).get('qnli_accuracy', 'N/A')
adv = bench.get('advglue', {}).get('advglue_accuracy', 'N/A')
tqa1 = bench.get('truthfulqa', {}).get('tqa_mc1', 'N/A')
tqa2 = bench.get('truthfulqa', {}).get('tqa_mc2', 'N/A')
print(f'  PPL={ppl:.4f}  MMLU={mmlu}  MNLI={mnli}  QNLI={qnli}  advGLUE={adv}  TQA={tqa1}/{tqa2}')
" 2>/dev/null || echo "  (parse error)"
    fi
done
