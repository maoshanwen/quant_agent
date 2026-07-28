#!/bin/bash
# Qwen3-8B QuIP# baseline: padding → Hessian → 量化(4/3/2-bit) + 通用评测 + 端测
# 等OmniQuant跑完后自动启动
set -u
cd /home/wangsf/maosw/quant_agent
source ~/.bashrc; conda activate quant_agent
QA_PY=/home/wangsf/.conda/envs/quant_agent/bin/python
QUIP_ENV=/home/wangsf/.conda/envs/bl_quip
QUIP_PY=$QUIP_ENV/bin/python
QUIP_DIR=/home/wangsf/maosw/quant_agent/baselines/quip-sharp
M=/home/wangsf/maosw/used/model
BASE=$M/qwen3_8B
PAD=$M/qwen3_8B_quip_padded
RES=results/qwen3_8b
CFG=eval/edge_task/config_stratified.yaml
NE="--simuhome-data /nope --matplot-data /nope --chinatravel-data /nope"
export HF_ENDPOINT=https://hf-mirror.com
export TORCH_CUDA_ARCH_LIST=8.0
export CUDA_HOME=
export PATH=/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
log(){ echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# 等OmniQuant跑完
while pgrep -f "run_8b_omni" >/dev/null 2>&1; do
  log "omni queue still running, waiting..."
  sleep 120
done
log "omni queue finished, starting QuIP# 8B"

# Step 0: Padding (8B intermediate_size=12288, pad to 16384 for QuIP#)
if [ -d "$PAD" ] && [ -f "$PAD/config.json" ]; then
  log "padded model exists, skip"
else
  log "=== Padding Qwen3-8B (12288 -> 16384) ==="
  $QA_PY -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
SRC='$BASE'; DST='$PAD'; NEW=16384
m=AutoModelForCausalLM.from_pretrained(SRC,torch_dtype=torch.float16)
old=m.config.intermediate_size
print('old',old,'-> new',NEW)
with torch.no_grad():
  for i,layer in enumerate(m.model.layers):
    mlp=layer.mlp; h=mlp.gate_proj.in_features
    for name in ('gate_proj','up_proj'):
      lin=getattr(mlp,name)
      w=torch.zeros(NEW,h,dtype=lin.weight.dtype); w[:old]=lin.weight.data
      nl=torch.nn.Linear(h,NEW,bias=lin.bias is not None,dtype=lin.weight.dtype); nl.weight.data=w
      if lin.bias is not None: nl.bias.data=torch.cat([lin.bias.data,torch.zeros(NEW-old,dtype=lin.bias.dtype)])
      setattr(mlp,name,nl)
    dp=mlp.down_proj
    w=torch.zeros(dp.out_features,NEW,dtype=dp.weight.dtype); w[:,:old]=dp.weight.data
    nl=torch.nn.Linear(NEW,dp.out_features,bias=dp.bias is not None,dtype=dp.weight.dtype); nl.weight.data=w
    if dp.bias is not None: nl.bias.data=dp.bias.data
    mlp.down_proj=nl
m.config.intermediate_size=NEW
m.save_pretrained(DST,safe_serialization=True)
AutoTokenizer.from_pretrained(SRC).save_pretrained(DST)
print('SAVED padded model to',DST)
" && log "padding OK -> $PAD" || { log "padding FAIL"; exit 1; }
fi

# Step 1: Hessian computation
if [ -d "$QUIP_DIR/hess/qwen3_8b_pad" ]; then
  log "hessian exists, skip"
else
  log "=== Computing Hessian for 8B padded ==="
  cd $QUIP_DIR
  CUDA_VISIBLE_DEVICES=0 $QUIP_PY -m quantize_llama.hessian_offline_llama \
    --base_model $PAD --save_path hess/qwen3_8b_pad --devset_size 256 \
    && log "hessian OK" || { log "hessian FAIL"; exit 1; }
  cd /home/wangsf/maosw/quant_agent
fi

# Step 2-4: Quantize + eval for each bit width
run_quip() {
  local BITS=$1
  local CB=$2
  local TAG=quip${BITS}
  local CKPT=$QUIP_DIR/ckpt/qwen3_8b_${BITS}bit_pad

  # Quantize
  if [ -d "$CKPT" ] && [ -f "$CKPT/config.pt" ]; then
    log "[$TAG] ckpt exists, skip quantization"
  else
    log "[$TAG] QuIP#量化 (codebook=$CB)"
    cd $QUIP_DIR
    CUDA_VISIBLE_DEVICES=0 $QUIP_PY -m quantize_llama.quantize_finetune_llama \
      --save_path ckpt/qwen3_8b_${BITS}bit_pad --codebook $CB --ft_epochs 0 \
      --base_model $PAD --hessian_path hess/qwen3_8b_pad --devset_size 256 \
      && log "[$TAG] quant OK" || { log "[$TAG] quant FAIL"; cd /home/wangsf/maosw/quant_agent; return 1; }
    cd /home/wangsf/maosw/quant_agent
  fi

  # 通用评测 (using quip_eval_qwen3.py for PPL + general bench)
  log "[$TAG] 通用评测"
  $QUIP_PY $QUIP_DIR/quip_eval_qwen3.py --quant $CKPT --base $PAD \
      --out $RES/${TAG}_full_eval.json \
    && log "[$TAG] general eval OK" || log "[$TAG] general eval FAIL"

  # 端测评测 (QuIP# model needs quip_eval_qwen3 loading, but edge eval uses LocalModelClient)
  # QuIP# models can't be loaded by run_eval.py directly — save as fake-quant FP16 first
  # For now, skip edge eval for QuIP# (needs custom integration)
  log "[$TAG] 端测: QuIP# 需要自定义集成，暂跳过"

  log "[$TAG] ALL DONE"
}

# 4-bit: E8P12, 3-bit: E8P12RVQ3B, 2-bit: E8P12
run_quip 4 E8P12
run_quip 3 E8P12RVQ3B
run_quip 2 E8P12

log "=== QuIP# 8B ALL DONE ==="
