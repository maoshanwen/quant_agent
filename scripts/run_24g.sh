#!/bin/bash
# ==============================================================
# 24GB NVIDIA GPU 上运行 Qwen3-8B 量化 Agent (统一评测)
#
# 硬件要求: NVIDIA GPU 24GB (3090 / 4090 / A5000 等)
# 模型: Qwen3-8B (/home/admin/workspace/aop_lab/app_data/Qwen3-8B)
#
# Agent 完整 Loop:
#   数据收集 → QLoRA 微调 → 敏感度分析 → GPTQ/AWQ 量化 → 统一评测 → 发布
#
# 统一评测体系 (每个数据集 10 条):
#   通用能力: PPL / MMLU / MNLI / QNLI / AdvGLUE / TruthfulQA
#   端侧任务: SimuHome / MatPlot / ChinaTravel
#
# 量化后模型输出:
#   /home/admin/workspace/aop_lab/app_data/Qwen3-8B_quant_*/
# ==============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# ---- 颜色 ----
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

MODEL_PATH="/home/admin/workspace/aop_lab/app_data/Qwen3-8B"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# 离线模式: 无外网时让 HF 立即失败并跳过下载, 避免反复重试卡死
# (本地模型/数据均已就绪; 如需联网评测可显式 export 这些变量为 0)
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

echo -e "${GREEN}=== Qwen3-8B 量化 Agent — 24GB NVIDIA GPU ===${NC}"
echo ""

# ---- 1. 检查环境 ----
echo -e "${YELLOW}[1/5] 检查环境...${NC}"

python -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available'
props = torch.cuda.get_device_properties(0)
mem_bytes = getattr(props, 'total_memory', None) or getattr(props, 'total_mem')
print(f'  GPU: {torch.cuda.get_device_name(0)}')
print(f'  显存: {mem_bytes / 1024**3:.1f} GB')
"

python -c "
import importlib, sys
required = ['transformers', 'peft', 'trl', 'bitsandbytes', 'datasets']
missing = []
broken = {}
for m in required:
    try:
        importlib.import_module(m)
    except ModuleNotFoundError as e:
        if e.name == m:
            missing.append(m)
        else:
            broken[m] = f'{type(e).__name__}: {e}'
    except Exception as e:
        broken[m] = f'{type(e).__name__}: {e}'
if broken:
    print('  依赖已安装但导入失败:')
    for m, err in broken.items():
        print(f'    {m}: {err}')
    sys.exit(1)
if missing:
    print(f'  缺少依赖: {missing}')
    print(f'  运行: pip install {\" \".join(missing)}')
    sys.exit(1)
print('  核心依赖: OK')
"

echo ""

# ---- 2. 检查模型 ----
echo -e "${YELLOW}[2/5] 检查模型...${NC}"
if [ -d "$MODEL_PATH" ]; then
    echo "  模型路径: $MODEL_PATH"
    SAFETENSORS=$(ls "$MODEL_PATH"/*.safetensors 2>/dev/null | wc -l)
    echo "  safetensors 文件: $SAFETENSORS"
else
    echo -e "  ${RED}模型不存在: $MODEL_PATH${NC}"
    echo "  请先下载: huggingface-cli download Qwen/Qwen3-8B --local-dir $MODEL_PATH"
    exit 1
fi

echo ""

# ---- 3. 检查量化后端 ----
echo -e "${YELLOW}[3/5] 检查量化后端...${NC}"
python -c "
import importlib
backends = {'auto_gptq': 'GPTQ', 'awq': 'AWQ'}
available = {}
for k, v in backends.items():
    try:
        importlib.import_module(k)
        available[k] = v
    except Exception:
        pass
if not available:
    print('  警告: 无量化后端 (auto-gptq 或 autoawq), 将只能用 RTN/BnB')
    print('  建议: pip install auto-gptq  或  pip install autoawq')
else:
    print(f'  量化后端: {list(available.values())}')
"

echo ""

# ---- 4. 验证配置 + 模块 ----
echo -e "${YELLOW}[4/5] 验证配置...${NC}"
python -m quant_agent --config configs/nvidia_24g.yaml --dry-run

python -c "
from quant_agent.executor import ModifierRegistry
ModifierRegistry.discover()
print(f'  可用 Modifiers: {ModifierRegistry.available()}')

from quant_agent.profiler.observer_base import Observer
from quant_agent.profiler.observers import *
print(f'  可用 Observers: {Observer.available()}')
"
echo ""

# ---- 5. 启动 Agent Loop ----
echo -e "${YELLOW}[5/5] 启动 Agent Loop (统一评测)...${NC}"
echo ""
echo "  模型: Qwen3-8B"
echo "  路径: $MODEL_PATH"
echo "  策略: QLoRA 微调 → GPTQ/AWQ 混合精度量化"
echo "  迭代: ${MAX_ITERATIONS:-1} 轮"
echo "  评测: 通用能力 (PPL/MMLU/MNLI/QNLI/AdvGLUE/TruthfulQA)"
echo "        端侧任务 (SimuHome/MatPlot/ChinaTravel)"
echo "  每个数据集: 10 条样本"
echo "  输出: ${MODEL_PATH}_quant_*/"
echo ""

# 创建输出目录
mkdir -p /home/admin/workspace/aop_lab/app_data/quant_agent_registry
mkdir -p /home/admin/workspace/aop_lab/app_data/quant_agent_logs

echo -e "${GREEN}============================================================${NC}"
python -m quant_agent \
    --config configs/nvidia_24g.yaml \
    --max-iterations "${MAX_ITERATIONS:-1}" \
    --log-level "${LOG_LEVEL:-INFO}"
