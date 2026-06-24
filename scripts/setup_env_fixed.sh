#!/bin/bash
# ==============================================================
# Quant Agent 环境设置脚本 (修复版)
#
# 用法:
#   bash scripts/setup_env_fixed.sh
#
# 改动:
#   - flash-attn 改为可选，不自动安装
# ==============================================================

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}=== Quant Agent 环境设置 ===${NC}"
echo ""

# ---- 检查 conda ----
if ! command -v conda &> /dev/null; then
    echo -e "${RED}错误: 未找到 conda${NC}"
    echo "请先安装 Miniconda 或 Anaconda"
    exit 1
fi

# ---- 检查环境是否存在 ----
ENV_NAME="quant_agent"
if conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${YELLOW}环境 ${ENV_NAME} 已存在${NC}"
    read -p "是否删除并重建? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "删除旧环境..."
        conda env remove -n $ENV_NAME -y
    else
        echo "使用现有环境"
        conda activate $ENV_NAME
    fi
fi

# ---- 创建环境 ----
if ! conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${YELLOW}创建 conda 环境...${NC}"
    conda create -n $ENV_NAME python=3.10 -y
    conda activate $ENV_NAME

    echo -e "${YELLOW}安装 PyTorch (CUDA 12.x)...${NC}"
    conda install -y pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

    echo -e "${YELLOW}安装基础依赖...${NC}"
    pip install numpy scipy scikit-learn pandas pyyaml tqdm matplotlib seaborn tensorboard

    echo -e "${YELLOW}安装 Transformers 和数据集...${NC}"
    pip install transformers>=4.35.0 accelerate>=0.24.0 sentencepiece datasets

    echo -e "${YELLOW}安装量化后端...${NC}"
    pip install auto-gptq>=0.7.0
    pip install autoawq>=0.1.8
    pip install bitsandbytes>=0.41.0
    pip install optimum>=1.14.0

    echo -e "${YELLOW}安装 LoRA / PEFT...${NC}"
    pip install peft>=0.7.0
    pip install trl>=0.7.0

    echo -e "${YELLOW}安装其他工具...${NC}"
    pip install jsonschema fastapi uvicorn geopy json-repair openai tabulate
    pip install gguf>=0.4.0

    echo ""
    echo -e "${GREEN}=== 核心依赖安装完成 ===${NC}"
    echo -e "${YELLOW}Flash Attention 未安装 (可选，需单独编译)${NC}"
    echo "如需安装: pip install flash-attn --no-build-isolation"
fi

# ---- 激活环境 ----
echo -e "${YELLOW}激活环境...${NC}"
eval "$(conda shell.bash hook)"
conda activate $ENV_NAME

# ---- 验证安装 ----
echo ""
echo -e "${GREEN}=== 验证安装 ===${NC}"

echo -e "${YELLOW}[1/4] 检查 PyTorch + CUDA...${NC}"
python -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  CUDA version: {torch.version.cuda}')
    print(f'  GPU count: {torch.cuda.device_count()}')
    print(f'  GPU name: {torch.cuda.get_device_name(0)}')
"

echo -e "${YELLOW}[2/4] 检查 Transformers...${NC}"
python -c "import transformers; print(f'  Transformers: {transformers.__version__}')"

echo -e "${YELLOW}[3/4] 检查量化后端...${NC}"
python -c "
backends = {
    'auto_gptq': 'GPTQ',
    'awq': 'AWQ',
    'bitsandbytes': 'BnB NF4',
}
available = []
missing = []
for pkg, name in backends.items():
    try:
        __import__(pkg)
        available.append(name)
    except ImportError:
        missing.append(name)

if available:
    print(f'  可用: {', '.join(available)}')
if missing:
    print(f'  缺失: {', '.join(missing)}')
"

echo -e "${YELLOW}[4/4] 检查 PEFT/TRL...${NC}"
python -c "
import peft, trl
print(f'  PEFT: {peft.__version__}')
print(f'  TRL: {trl.__version__}')
"

echo ""
echo -e "${GREEN}=== 环境设置完成 ===${NC}"
echo ""
echo "使用方法:"
echo "  conda activate $ENV_NAME"
echo "  bash scripts/run_a100.sh"
