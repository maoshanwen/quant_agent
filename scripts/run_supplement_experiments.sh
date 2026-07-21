#!/bin/bash
# 补充实验批量队列 - 在 n2 上运行
#
# 包含:
# 1. 数据量敏感性实验 (500/1000/2000/4000 samples × 2/3-bit)
# 2. Re-quantize vs Keep FP16 Adapter 对比
#
# 用法:
#   ssh n2
#   cd /data/quant_agent
#   bash scripts/run_supplement_experiments.sh

set -e

BASE_MODEL="/home/wangsf/maosw/used/model/qwen3_14B"
RESULTS_DIR="/home/wangsf/maosw/quant_agent/results"
LOG_DIR="/home/wangsf/maosw/quant_agent/logs/supplement"

mkdir -p "$LOG_DIR"

echo "=========================================="
echo "补充实验队列 - $(date)"
echo "=========================================="

# 实验 1: 数据量敏感性
echo ""
echo "[1/2] 数据量敏感性实验"
echo "-------------------------------------------"
python scripts/exp_data_sensitivity.py \
    --base "$BASE_MODEL" \
    --output "$RESULTS_DIR/data_sensitivity" \
    2>&1 | tee "$LOG_DIR/data_sensitivity_$(date +%Y%m%d_%H%M%S).log"

echo ""
echo "[1/2] 完成 - $(date)"

# 实验 2: Re-quantize vs Keep FP16 Adapter
echo ""
echo "[2/2] Re-quantize vs Adapter 对比"
echo "-------------------------------------------"
python scripts/exp_requant_vs_adapter.py \
    --base "$BASE_MODEL" \
    --output "$RESULTS_DIR/requant_vs_adapter" \
    2>&1 | tee "$LOG_DIR/requant_vs_adapter_$(date +%Y%m%d_%H%M%S).log"

echo ""
echo "[2/2] 完成 - $(date)"

echo ""
echo "=========================================="
echo "全部完成 - $(date)"
echo "=========================================="

# 汇总结果
echo ""
echo "结果汇总:"
echo "-------------------------------------------"
echo "数据量敏感性:"
cat "$RESULTS_DIR/data_sensitivity/data_sensitivity_results.json" 2>/dev/null || echo "  (未生成)"
echo ""
echo "Re-quantize vs Adapter:"
cat "$RESULTS_DIR/requant_vs_adapter/requant_vs_adapter_results.json" 2>/dev/null || echo "  (未生成)"
