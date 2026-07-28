# Agent 论文补充实验清单

> 创建时间：2026-07-28
> 状态：待执行
> 执行环境：SSH n1 (GPU 服务器)

---

## 最高优先级（🔴）

### 1. 纯在线适配对照实验
- **目的**：归因——0.15→0.44 的增益是训练的功劳还是诊断驱动的？
- **方法**：去掉诊断前端 + learnable trigger，纯 QAT（低秩补偿器）跑 1500 轮在线适配
- **指标**：SimuHome score
- **模型**：Qwen3-14B @2-bit
- **预计**：如果纯QAT也能到 ~0.4x，说明诊断前端贡献有限

### 2. FP16 同等在线适配对照
- **目的**：公平参照系——量化模型经过了训练，FP16 没经过训练，比较不公平
- **方法**：FP16 Qwen3-14B 跑 1500 轮在线适配（同样低秩补偿器）
- **指标**：SimuHome score
- **模型**：Qwen3-14B
- **预计**：FP16 适配后大概率 >0.44，作为能力上界

### 3. Gemma 2 9B 跨模型实验
- **目的**：泛化性验证，"across different model architectures"
- **方法**：Gemma 2 9B @2-bit/3-bit/4-bit，跑 SimuHome 分层评测 + Table 1 全量
- **指标**：SimuHome L1-L4 score、PPL (如有)
- **模型**：Gemma 2 9B
- **预计**：验证"难度放大损伤"是否模型无关

---

## 高优先级（🟡）

### 4. 跳变层检测 vs 随机选层消融
- **目的**：诊断前端必要性
- **方法**：对比 (a) IQR跳变层检测 (b) 随机选同样数量层 (c) 不诊断纯QAT
- **指标**：PPL 恢复量、SimuHome score
- **模型**：Qwen3-14B @2-bit

### 5. 多 seed SimuHome 在线适配
- **目的**：统计显著性——0.15→0.44 是否稳定
- **方法**：3-5 个 seed 跑 1500 轮在线适配
- **指标**：均值 ± 标准差、置信区间
- **模型**：Qwen3-14B @2-bit

### 6. MatPlotAgent / ChinaTravel 在线适配具体数字
- **目的**：证据完整度——正文只说 "monotonic increase"
- **方法**：补充 MatPlotAgent 和 ChinaTravel 的 1500 轮适配曲线数据
- **指标**：各 benchmark 的 score 变化
- **模型**：Qwen3-14B @2-bit

---

## 中优先级（🟢）

### 7. 边缘训练开销实测
- **目的**：回应"边缘设备做训练不现实"的质疑
- **方法**：实测单次适配训练的显存峰值、时间、算力
- **指标**：GPU memory (GB)、time per adaptation (s)、FLOPs
- **模型**：Qwen3-14B @2-bit

### 8. SOTA 2-bit 基线补全
- **目的**：baseline 覆盖
- **方法**：GPTQ@2、AQLM@2 在 SimuHome 上的评测
- **指标**：SimuHome 分层 score
- **模型**：Qwen3-14B
