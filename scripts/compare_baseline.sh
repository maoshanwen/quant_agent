#!/bin/bash
# ==============================================================
# 一键对比: 直接量化 vs Agent 量化
#
# 实验设计:
#   A. Baseline — 原始 Qwen3-8B 直接 bnb_nf4 量化 (无微调)
#   B. Agent    — QLoRA 微调后 bnb_nf4 量化 (registry stable / 最新产物)
#   同一评测集: eval/general/smart_home_test.jsonl
#
# 用法:
#   bash scripts/compare_baseline.sh                      # 默认 20 条, ~15min
#   EVAL_MAX_SAMPLES=0 bash scripts/compare_baseline.sh   # 全量 170 条, ~2h+
#   AGENT_MODEL=/path/to/merged_quant_xxx bash scripts/compare_baseline.sh
# ==============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

CONFIG="${CONFIG:-configs/nvidia_24g.yaml}"
MAX_SAMPLES="${EVAL_MAX_SAMPLES:-20}"
BENCH_ROUNDS="${BENCH_ROUNDS:-3}"

ARGS=(--config "$CONFIG" --bench-rounds "$BENCH_ROUNDS")
if [ "$MAX_SAMPLES" != "0" ]; then
  ARGS+=(--max-samples "$MAX_SAMPLES")
fi
if [ -n "${AGENT_MODEL:-}" ]; then
  ARGS+=(--agent-model "$AGENT_MODEL")
fi
if [ -n "${BASELINE_DIR:-}" ]; then
  ARGS+=(--baseline-dir "$BASELINE_DIR")
fi
if [ "${FORCE_BASELINE_QUANT:-0}" = "1" ]; then
  ARGS+=(--force-baseline-quant)
fi
if [ "${SKIP_PPL:-0}" = "1" ]; then
  ARGS+=(--no-ppl)
fi
if [ "${SKIP_BENCH:-0}" = "1" ]; then
  ARGS+=(--no-bench)
fi

echo "=== 量化对比实验: Baseline vs Agent ==="
echo "  配置: $CONFIG"
if [ "$MAX_SAMPLES" = "0" ]; then
  echo "  评测样本: 全部 (~170 条, 预计 2h+)"
else
  echo "  评测样本: $MAX_SAMPLES 条 (预计 ~15min)"
fi
echo ""
echo "  步骤:"
echo "    [1/5] Baseline 直接 bnb_nf4 量化 (首次 ~1min, 之后复用缓存)"
echo "    [2/5] 加载 Baseline 模型 + 逐条生成评测"
echo "    [3/5] Baseline PPL + 速度测试"
echo "    [4/5] 加载 Agent 模型 + 逐条生成评测"
echo "    [5/5] Agent PPL + 速度测试 → 输出对比表"
echo ""

python -m quant_agent.compare_baseline "${ARGS[@]}"
