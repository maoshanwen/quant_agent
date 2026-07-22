#!/bin/bash
# ============================================================
# 2-bit 边缘任务评测 — 收集模型回答用于论文附录
# 依次跑: FP16 / OmniQuant@2 / QuIP#@2 / WSQ@2(纯) / fullstack@2(d=8)
# 每个模型跑 matplot / chinatravel / simuhome 三个任务
# ============================================================
set -euo pipefail

PROJECT_DIR="/home/wangsf/maosw/quant_agent"
MODEL_BASE="/home/wangsf/maosw/used/model"
GPU="${GPU:-0}"
OUTPUT_BASE="${PROJECT_DIR}/results/edge_2bit_samples"

cd "$PROJECT_DIR"
source activate quant_agent 2>/dev/null || conda activate quant_agent 2>/dev/null || true

# 模型列表: name|path
MODELS=(
  "fp16|${MODEL_BASE}/qwen3_14B"
  "omniquant_2bit|${MODEL_BASE}/qwen3_14B_omni_2bit"
  "quip_2bit|${MODEL_BASE}/qwen3_14B_quip_padded"
  "wsq2_pure|${MODEL_BASE}/qwen3_14B_atomic_wsq_2bit"
  "fullstack_2bit_d8|${MODEL_BASE}/qwen3_14B_wsq2_rotvq8_qat_fq"
)

for entry in "${MODELS[@]}"; do
  name="${entry%%|*}"
  model_path="${entry##*|}"
  out_dir="${OUTPUT_BASE}/${name}"

  echo ""
  echo "============================================"
  echo "  Model: $name"
  echo "  Path:  $model_path"
  echo "  Out:   $out_dir"
  echo "  GPU:   $GPU"
  echo "============================================"

  if [ ! -d "$model_path" ]; then
    echo "[WARN] Model path not found: $model_path — skipping"
    continue
  fi

  mkdir -p "$out_dir"

  # 三个任务一起跑（精简配置：每难度层5样本）
  CUDA_VISIBLE_DEVICES=$GPU python eval/edge_task/run_eval.py \
    --config eval/edge_task/config_stratified_mini.yaml \
    --model-path "$model_path" \
    --output-dir "$out_dir" \
    2>&1 | tee "${out_dir}/run.log"

  echo "[DONE] $name — results in $out_dir"
done

echo ""
echo "=== All 2-bit evaluations complete ==="
echo "Results in: $OUTPUT_BASE"
