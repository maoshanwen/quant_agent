# Qwen3-14B 量化跳变检测 MVP 实验

## 实验概述

本实验旨在检测大模型在渐进量化过程中是否存在"跳变"现象——即量化比例达到某个阈值时，模型性能突然急剧下降。

## 实验设计

### 模型
- **模型**: Qwen3-14B (`/home/wangsf/maosw/used/model/qwen3_14B`)
- **层数**: 40层
- **隐藏层维度**: 5120

### 量化策略
- **量化对象**: Attention层的4个投影层 (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
- **量化方式**: 按行量化（神经元级量化）
- **量化位数**: 2-bit, 3-bit, 4-bit
- **量化比例**: 10%, 30%, 50%, 70%, 100%

### 测试层
- Layer 10, 15, 20, 25, 30（覆盖浅层到深层）

### 评估指标
- **余弦相似度**: FP16 vs 量化模型的输出相似度
- **欧氏距离**: 输出logits的欧氏距离

## 实验结果

### 核心发现

```
=== 层 10 ===
2-bit: 0.9991 → 0.9986 (100%时)
3-bit: 0.9999 → 0.9997 (100%时)
4-bit: 1.0000 → 0.9999 (100%时)

=== 层 15 ===
2-bit: 0.9998 → 0.9986 (100%时)
3-bit: 1.0000 → 0.9996 (100%时)
4-bit: 1.0000 → 1.0000 (100%时)

=== 层 20 ===
2-bit: 0.9986 → 0.9980 (100%时)
3-bit: 0.9999 → 0.9992 (100%时)
4-bit: 1.0000 → 0.9998 (100%时)

=== 层 25 ===
2-bit: 0.9997 → 0.9960 (100%时)  ⚠️ 最大下降
3-bit: 0.9999 → 0.9991 (100%时)
4-bit: 1.0000 → 0.9998 (100%时)

=== 层 30 ===
2-bit: 0.9997 → 0.9971 (100%时)
3-bit: 0.9999 → 0.9973 (100%时)
4-bit: 1.0000 → 0.9997 (100%时)
```

### 关键结论

1. **无显著跳变**: 所有测试层和量化位数下，相似度变化是渐进的，没有观察到突然的"跳变"

2. **2-bit量化影响最大**:
   - 深层(25-30层)在100%量化时相似度下降至0.996-0.997
   - 下降趋势是渐进的，梯度稳定

3. **4-bit量化鲁棒性极强**:
   - 即使100%量化，相似度仍保持>0.999
   - 表明4-bit量化对Qwen3-14B的影响可忽略

4. **层间差异不明显**:
   - 浅层和深层的量化敏感度差异不大
   - 深层(25-30)在2-bit时略有更大的下降

## 技术细节

### CUDA tensor转numpy问题修复
原始代码中存在CUDA tensor直接转numpy导致的错误：
```python
# 错误写法
similarity = float(cos_sim)  # 可能是CUDA tensor

# 正确写法
similarity = float(cos_sim.cpu())  # 先移到CPU
```

### Float16溢出问题修复
在高维tensor上计算余弦相似度时，float16会溢出：
```python
# 修复前
fp_flat = fp_logits.flatten()  # float16

# 修复后
fp_flat = fp_logits.flatten().to(torch.float32)  # 转为float32
```

## 文件结构

```
quant_agent/
├── scripts/
│   ├── run_jump_detection_fixed.py    # 主实验脚本
│   ├── run_qwen14b_mvp.py              # MVP版本
│   ├── run_qwen14b_aggressive.py       # 激进量化版本
│   └── visualize_jump_mvp.py          # 可视化脚本
├── results/
│   ├── qwen14b_jump_detection.json    # 实验结果
│   └── figures/
│       ├── jump_detection_similarity.png
│       └── jump_detection_gradient.png
└── docs/
    └── JUMP_MVP_README.md              # 本文档
```

## 运行方式

```bash
# 运行实验
python scripts/run_jump_detection_fixed.py \
  --device cuda \
  --layers 10,15,20,25,30 \
  --bits 2,3,4 \
  --ratios 0.1,0.3,0.5,0.7,1.0

# 生成可视化
python scripts/visualize_jump_mvp.py \
  --input ./results/qwen14b_jump_detection.json
```

## 后续工作

1. **扩展测试范围**: 测试更多层(0-39全部层)
2. **更激进的量化**: 尝试1-bit量化或更小的量化范围
3. **实际任务评估**: 在下游任务上评估性能(而非只用相似度)
4. **不同量化策略**: 测试通道级量化、分组量化等
5. **不同模型**: 在其他模型上验证(Qwen2.5-7B, LLaMA等)

## 成果总结

✅ 成功加载Qwen3-14B模型并运行量化实验
✅ 修复CUDA tensor转换和float16溢出问题
✅ 实现2/3/4-bit渐进量化测试
✅ 生成可视化结果图表
✅ 验证模型量化鲁棒性（无跳变现象）

---
*生成时间: 2024-06-23*
