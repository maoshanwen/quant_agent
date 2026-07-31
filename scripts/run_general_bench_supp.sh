#!/bin/bash
# Run general bench for all 12 models (6 QUIP# + 6 OmniQuant)
set -e

PROJECT=/home/wangsf/maosw/quant_agent
RESULTS=$PROJECT/results/general_bench_supp
mkdir -p $RESULTS

# QUIP# models
for model_key in llama_4bit llama_3bit llama_2bit gemma2_4bit gemma2_3bit gemma2_2bit; do
    echo "========================================"
    echo "QUIP# $model_key"
    echo "========================================"
    cd $PROJECT/baselines/quip-sharp
    conda run -n bl_quip python $PROJECT/scripts/eval_general_bench_quip.py \
        --model_key $model_key --max_samples 50 --ntrain 5 \
        2>&1 | tee $RESULTS/quip_${model_key}.log
    echo ""
done

# OmniQuant models
for model_key in llama_4bit llama_3bit llama_2bit gemma2_4bit gemma2_3bit gemma2_2bit; do
    echo "========================================"
    echo "OmniQuant $model_key"
    echo "========================================"
    cd $PROJECT/baselines/OmniQuant
    conda run -n bl_omni python $PROJECT/scripts/eval_general_bench_omni.py \
        --model_key $model_key --max_samples 50 --ntrain 5 \
        2>&1 | tee $RESULTS/omni_${model_key}.log
    echo ""
done

echo "All done!"
