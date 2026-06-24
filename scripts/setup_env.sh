#!/bin/bash
# ==============================================================
# Quant Agent 环境设置脚本
#
# 用法:
#   bash scripts/setup_env.sh
#
# 功能:
#   1. 创建 conda 环境
#   2. 安装所有依赖
#   3. 验证量化后端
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
    conda env create -f environment.yml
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
    print(f'  安装命令: pip install {' '.join(missing.keys())}')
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
