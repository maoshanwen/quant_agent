# 论文草稿 — Quantization Jump Points: Fine-Grained Analysis of Degradation in LLM Quantization

> **投稿目标：AAAI 2027（正文 7 页 + 参考文献 + 附录）**
> **叙事主线：** 细粒度量化 → 发现跳变劣变点 → 分析跳变规律 → 利用跳变指导量化

---

## Title

- [ ] TODO: 确定最终标题。候选:
  - "Quantization Jump Points: Fine-Grained Analysis of Degradation in LLM Quantization"
  - "Where Does Quantization Break? Discovering Jump Degradation Points in LLMs via Atomic Quantization"
  - "Beyond One-Shot: Gradual Quantization Reveals Jump Degradation Points in Large Language Models"

---

## Abstract (~150 词)

- [ ] TODO: 撰写 Abstract

**要素清单:**
1. 问题: 现有量化方法具备一定的敏感度分析能力（Hessian / MSE / 激活感知），但这些分析是**静态的、单信号的、层级粒度的**——它们回答"哪层敏感"，却无法回答"量化过程中误差在哪一步、哪个神经元上突然恶化，又如何跨层级联传播"
2. 区分: 跳变劣变点 ≠ 激活 outlier (SmoothQuant)。Outlier 是量化前就存在的激活幅度异常（静态属性）；跳变是量化过程中涌现的误差突变（动态现象），包括与 outlier 无关的跨层级联放大
3. 发现: 通过原子级渐进量化，首次发现并定义"量化跳变劣变点" (quantization jump degradation points)
4. 方法: 提出原子渐进量化框架，支持逐层逐神经元的全链路追踪 (激活+KV+参数扰动多信号联合) + 跳变检测
5. 实验发现:
   - 跳变点普遍存在于不同架构 (LLaMA3/Gemma2/Qwen)
   - 不同位宽的跳变点存在 [一致性/差异性 — 待实验确认]
   - 跳变点 [部分/大部分] 由模型结构决定，[部分] 受数据影响 — 待实验确认
6. 应用: 基于跳变检测的渐进量化策略在低位宽 (2-3bit) 场景下优于一次性方法
7. 结果: 在 PPL/MMLU 上与 GPTQ/AWQ 持平或更优

---

## §1 Introduction (1 页)

### §1.1 Background + Motivation

- [ ] TODO: 撰写背景段落

**写作要点:**
- LLM 部署到边缘设备的需求 → 量化是关键技术
- 现有量化方法 (GPTQ/AWQ/QuIP#) 并非完全"盲目" — 它们具备敏感度分析能力:
  - GPTQ 用 Hessian 矩阵衡量权重扰动对输出的影响
  - AWQ 用激活感知度判断哪些权重通道更重要
  - 常见做法: 逐层量化 → 测 MSE/PPL 变化 → 得到每层敏感度排名
- **但这些分析的局限性:**
  1. **静态的**: 分析一次得到固定排名，不观测量化过程中误差如何逐步演变
  2. **单信号的**: 通常只看 MSE 或 Hessian 一个指标，不联合追踪激活 + KV + 参数扰动
  3. **层级粒度的**: 回答"哪层敏感"，但不回答"层内哪些神经元导致了误差陡增"
  4. **不关注突变**: 不追踪误差梯度的突然跳变，也不分析跨层的级联放大效应
- 因此: 现有分析回答的是"量化后哪里差"，本文要回答的是"量化过程中误差在哪里、如何突然恶化"
- 类比: 就像研究材料断裂 — 不能只知道哪个位置最薄弱(敏感度)，还要看裂纹是如何扩展和突变的(跳变)

### §1.2 Core Question

- [ ] TODO: 撰写核心问题段落

**写作要点:**
- 提出三个研究问题 (RQ):
  - RQ1: 细粒度量化是否存在"跳变劣变点"——某些层/神经元的误差在量化过程中突然陡增？
  - RQ2: 不同位宽 (8/4/3/2) 下的跳变点是否一致？
  - RQ3: 不同校准数据下的跳变点是否一致？（即跳变是模型结构决定的还是数据驱动的）

### §1.3 Our Approach

- [ ] TODO: 撰写方法概述段落

**写作要点:**
- 为回答上述问题，提出"原子渐进量化"框架
- 核心思路: 不一步到位，而是从高精度 (8bit) 逐步压缩 (4→3→2)
- 每步进行全链路追踪: 激活误差 / KV 漂移 / 参数扰动
- 逐层逐神经元的跳变检测 + 归因
- 强调: 框架本身不是目的，是为了 **观测和分析** 量化跳变现象的工具

### §1.4 Contributions

- [ ] TODO: 撰写贡献列表

**贡献清单 (4 条):**
1. **现象发现**: 首次定义并实证"量化跳变劣变点"——区别于已知的激活 outlier (静态数值异常)，跳变是量化过程中涌现的误差突变 (动态过程现象)，在 LLaMA3/Gemma2/Qwen 三个架构上验证其普遍存在性
2. **规律分析**: 系统分析跳变点的跨位宽一致性和跨数据一致性，揭示 [具体规律 — 待实验填充]，超越现有静态、单信号、层级粒度的敏感度分析
3. **方法框架**: 提出原子渐进量化框架 + 多信号全链路跳变检测 (激活+KV+参数扰动联合追踪 + 神经元级归因)，弥补现有敏感度分析在动态性、多信号、细粒度三个维度的不足
4. **应用验证**: 在低位宽 (2-3bit) 场景下，基于跳变引导的渐进量化显著优于一次性方法，精度提升是理解跳变机制的副产品

---

## §2 Related Work (0.5 页)

### §2.1 Weight Quantization

- [ ] TODO: 撰写权重量化相关工作

**必须覆盖:**
- GPTQ (Frantar et al., 2023): Hessian-based weight quantization
- AWQ (Lin et al., 2024): Activation-aware weight quantization
- QuIP# (Chee et al., 2024): Incoherence processing
- SmoothQuant (Xiao et al., 2023): W8A8 activation smoothing
- PAROQUANT: [补充引用信息]

**关键 positioning:** 这些方法都是一次性量化，关注"量化后精度"而非"量化过程中的精度变化"

### §2.2 KV Cache Quantization

- [ ] TODO: 撰写 KV cache 量化相关工作

**必须覆盖:**
- KIVI (ICML 2025)
- CacheQuant (2026)
- Gear (NeurIPS 2025)

**关键 positioning:** KV cache 量化是推理时的正交维度，本文关注的跳变现象同样存在于 KV 维度

### §2.3 Quantization Sensitivity Analysis

- [ ] TODO: 撰写量化敏感度分析相关工作

**必须覆盖:**
- **Per-layer sensitivity**: 逐层量化 → 测 PPL 变化 → 敏感度排名 (常见于混合精度量化)
- **Hessian-based**: GPTQ 用 Hessian 信息做逐列权重量化; OWQ/SpQR 用 Hessian 做 per-column/per-row 敏感度
- **Activation-aware**: AWQ 根据激活幅度判断权重重要性
- **混合精度量化**: HAWQ, HAQ 等根据敏感度分配不同位宽
- **量化误差传播**: 部分工作分析量化误差如何跨层积累

**关键 positioning (Table 对比):**

| 维度 | 现有敏感度分析 | 本文跳变劣变点 |
|------|---------------|---------------|
| 分析时机 | 量化前/量化后，静态一次 | 量化过程中，动态逐步 |
| 信号数量 | 单信号 (MSE 或 Hessian) | 多信号联合 (激活+KV+参数扰动) |
| 空间粒度 | 层级 / per-channel | 层级 + 神经元级归因 |
| 时间粒度 | 无 (一次性结果) | 逐位宽、逐步追踪误差演变 |
| 关注点 | "哪层敏感" | "误差在哪一步突变、如何级联传播" |

> 审稿人可能会问: "现有 Hessian-based 方法已经做了 per-column 敏感度分析, 你的方法有什么本质区别?" 回答: Hessian 是量化前对权重扰动敏感性的静态估计; 跳变检测是量化过程中对误差传播的动态观测。Hessian 高 ≠ 一定跳变 (补偿机制可能吸收), Hessian 低 ≠ 不跳变 (级联放大可能从上游传入)。两者正交互补。

### §2.4 Activation Outliers vs. Jump Degradation Points

- [ ] TODO: 撰写 outlier vs 跳变的区分段落 (审稿人防御)

**这一段必须写清楚，审稿人一定会问 "跟 SmoothQuant 的 outlier 有啥区别"。**

**写作要点:**

| | Activation Outlier (SmoothQuant 等) | Jump Degradation Point (本文) |
|---|---|---|
| **何时存在** | 量化前 — FP 模型中天然存在 | 量化过程中涌现 |
| **是什么** | 某些 channel 的激活幅度异常大 (如 100×) | 某层/某神经元的量化误差梯度突然陡增 |
| **属性** | 模型的静态数值特征 | 量化过程的动态现象 |
| **解法** | 数学等价变换: 把激活的大值转移到权重上 | 渐进策略调整: 提 bits / 换方法 / 保护神经元 |
| **因果关系** | — | 有 outlier 的层可能更容易跳变，但跳变不等于 outlier |

**关键论证:**
- Outlier → SmoothQuant 解决的是"量化前模型自身的数值病态"
- 跳变 → 本文解决的是"量化过程中误差如何突变和传播"
- 一个层没有 outlier 也可能跳变 (cascading: 上游误差传入导致本层放大)
- 一个层有 outlier 也可能不跳变 (如果量化方法恰好处理得当)
- 两者正交: outlier 是量化的"输入端"问题, 跳变是量化的"过程端"问题

---

## §3 Method (1.5 页)

### §3.1 Atomic Gradual Quantization

- [ ] TODO: 撰写渐进量化机制

**写作要点:**
- Top-down 渐进策略: initial_bits (8) → target_bits (4/3/2)，每轮 halving
- 每轮循环: 量化 → 追踪 → 检测跳变 → 决策 (继续压 / 补救 / 保持)
- 逐层逐 chunk 执行: 任意时刻 GPU 上只有一层 + 一个 chunk 的副本
- 神经元级混合精度: outlier/重要神经元用 high_bits 保护
- **公式**: 渐进压缩规则
  - $b_{l}^{(t+1)} = \max(b_{l}^{(t)} / 2, b_{target})$ if layer $l$ passes jump check
  - $b_{l}^{(t+1)} = b_{l}^{(t)}$ if layer $l$ has jump (hold)

### §3.2 Full-Pipeline Lifecycle Tracing

- [ ] TODO: 撰写全链路追踪

**写作要点:**
- 追踪三个信号: 激活误差 (activation MSE/cosine), KV 漂移 (KV key/value MSE), 参数扰动 (weight perturbation)
- FP baseline pass → 量化后 pass → 逐层对比
- 输出: error_curve, kv_drift_curve, param_perturb_curve, amplification_curve
- **公式**: 逐层误差定义
  - Activation error: $e_{act}^{(l)} = \text{MSE}(h_{fp}^{(l)}, h_{q}^{(l)})$
  - KV drift: $e_{kv}^{(l)} = \text{MSE}(K_{fp}^{(l)}, K_{q}^{(l)}) + \text{MSE}(V_{fp}^{(l)}, V_{q}^{(l)})$
  - Error amplification: $\alpha^{(l)} = e_{act}^{(l)} / e_{act}^{(l-1)}$

### §3.3 Jump Detection and Neuron Attribution

- [ ] TODO: 撰写跳变检测方法

**写作要点:**
- 跳变定义: 逐层误差梯度 $\Delta e^{(l)} = e^{(l)} - e^{(l-1)}$ 超过统计阈值
- 三种阈值方法:
  - 3-sigma: $\mu + 3\sigma$ (正态)
  - IQR: $Q_3 + 1.5 \times \text{IQR}$ (稳健, 默认)
  - MAD: $\text{median} + 3 \times \text{MAD} \times 1.4826$ (极端值稳健)
- 跳变类型分类:
  - Gradual: 误差缓慢积累
  - Sudden: 某层误差陡增
  - Cumulative: 多层连续小跳变叠加
  - Cascading: 一层跳变引发后续层放大 ($\alpha^{(l)} > 1.5$ 连续段)
- 神经元级归因: 对跳变层做 per-neuron 误差分解，定位具体跳变神经元
- **Algorithm**: 伪代码 (Algorithm 1: Atomic Gradual Quantization with Jump Detection)

- [ ] TODO: 写 Algorithm 1 伪代码

---

## §4 Experiments (3 页)

### §4.1 Experimental Setup

- [ ] TODO: 撰写实验设置

**内容:**
- 模型: LLaMA3-8B, Gemma2-9B, Qwen-14B
- 位宽: 8 / 4 / 3 / 2 bit
- 校准数据: WikiText-2 (默认), 另 4 组用于 X3
- 评测: WikiText-2 PPL, MMLU 5-shot, C-Eval
- 跳变检测: IQR (默认)
- Baseline: GPTQ, AWQ, KIVI, GPTQ+KIVI
- 硬件: [填写实际 GPU 信息]
- 实现: 基于 HuggingFace Transformers, PyTorch

### §4.2 RQ1: Do Jump Degradation Points Exist?

- [ ] TODO: 跑完 X1 实验后撰写

**段落结构:**
1. 实验设计说明 (2~3 句)
2. 主要发现 (引用 Figure 2/3):
   - 跳变点普遍存在: 在三个模型上均观测到
   - 跳变不均匀: 并非所有层等概率跳变
   - 跳变类型: sudden 和 cascading 最具危害
3. 粒度对比: 粗粒度无法观测 → 细粒度才能发现
4. 小结: "These results confirm that jump degradation points are a real and prevalent phenomenon..."

**对应 Figure:**
- [ ] TODO: Figure 2 — 逐层误差曲线 + 跳变标注 (3 模型并排)
- [ ] TODO: Figure 3 — 跳变类型分布 + 神经元归因热力图

### §4.3 RQ2: Are Jump Points Consistent Across Bit-Widths?

- [ ] TODO: 跑完 X2 实验后撰写

**段落结构:**
1. 实验设计 (2 句)
2. Jaccard 分析结果 (引用 Figure 4)
3. 关键发现: [待实验] 是递进暴露还是模式切换
4. 实践意义: 如果一致 → 可以用高位宽预测低位宽跳变; 如果不一致 → 每种位宽需要独立检测

**对应 Figure:**
- [ ] TODO: Figure 4 — 跨位宽跳变层热力图 + Jaccard 矩阵

### §4.4 RQ3: Are Jump Points Consistent Across Calibration Data?

- [ ] TODO: 跑完 X3 实验后撰写

**段落结构:**
1. 实验设计 (2 句): 5 组不同领域数据, Qwen-14B, 4bit
2. 稳定性分析结果 (引用 Figure 5)
3. 稳定核心 vs 数据敏感层的比例和特征
4. 实践意义: 稳定核心 → 离线分析一次即可; 数据敏感 → 需要 online 检测

**对应 Figure:**
- [ ] TODO: Figure 5 — 跨数据跳变稳定性矩阵

### §4.5 Ablation: Does Jump Detection Help?

- [ ] TODO: 跑完 A1+A2 实验后撰写

**段落结构:**
1. 4 个变体说明 (Full / No-Remedy / No-Detect / OneShot)
2. PPL/MMLU 结果 (引用 Table 1)
3. 渐进过程 PPL 曲线分析 (引用 Figure 6)
4. 论证链: 跳变存在 → 检测有效 → 补救提升精度

**对应 Table / Figure:**
- [ ] TODO: Table 1 — 消融结果 (4 变体 × 3 位宽 × PPL/MMLU)
- [ ] TODO: Figure 6 — 渐进过程 PPL 变化曲线

### §4.6 Comparison with State-of-the-Art

- [ ] TODO: 跑完 E1 精简实验后撰写

**段落结构:**
1. 设置说明 (1 句)
2. 结果 (引用 Table 2): 4bit 持平, 2bit 优于
3. 强调: 本文贡献不在于"更高精度"，而在于"理解跳变机制"——精度提升是理解的副产品

**对应 Table:**
- [ ] TODO: Table 2 — SOTA 对比 (5 方法 × 2 位宽 × 3 模型 × PPL/MMLU)

---

## §5 Conclusion (0.5 页)

- [ ] TODO: 撰写结论

**要素:**
1. 总结三个发现 (RQ1/RQ2/RQ3 的答案)
2. 实践意义: 跳变检测可以指导量化策略，在低位宽场景下获得更好精度
3. 局限性:
   - [ ] TODO: 列出局限性。候选:
     - 渐进量化比一次性慢 (多轮迭代)
     - 只在 decoder-only 架构上验证
     - 跳变检测依赖统计阈值，非 learned
4. 未来工作:
   - [ ] TODO: 列出未来方向。候选:
     - 跳变预测: 不跑量化就能预测哪些层会跳变
     - 跳变感知的训练 (quantization-aware training with jump awareness)
     - 扩展到更多架构 (MoE, encoder-decoder)

---

## References

- [ ] TODO: 整理参考文献列表

**必须引用:**
- GPTQ: Frantar et al., 2023
- AWQ: Lin et al., 2024
- QuIP#: Chee et al., 2024
- SmoothQuant: Xiao et al., 2023
- KIVI: [ICML 2025 引用信息]
- CacheQuant: [2026 引用信息]
- Gear: [NeurIPS 2025 引用信息]
- PAROQUANT: [引用信息]
- LLaMA3: Meta, 2024
- Gemma2: Google, 2024
- Qwen: Alibaba, 2024

**可能需要引用:**
- 量化综述
- 混合精度量化
- 敏感度分析相关工作
- 量化误差传播分析
- MMLU, C-Eval benchmark

---

## Appendix

### Appendix A: Full Weight Quantization Comparison

- [ ] TODO: E1-full 完整结果表

### Appendix B: KV Cache Quantization Comparison

- [ ] TODO: E2 结果表 + KV 漂移曲线

### Appendix C: Full-Pipeline Combination Comparison

- [ ] TODO: E3 结果表

### Appendix D: Neuron-Level Protection Ablation

- [ ] TODO: A3 结果表

### Appendix E: KV Gradual Compression Ablation

- [ ] TODO: A4 结果表 + KV 漂移曲线

### Appendix F: Implementation Details

- [ ] TODO: 原子渐进量化的详细配置参数
- [ ] TODO: 跳变检测的超参数分析 (3sigma vs IQR vs MAD 的检出率对比)
- [ ] TODO: 内存占用分析 (量化过程中的峰值内存)

### Appendix G: Additional Visualizations

- [ ] TODO: 更多模型的误差曲线
- [ ] TODO: 所有位宽的神经元归因热力图
- [ ] TODO: 跳变层的 case study (选 2~3 个典型跳变层深入分析)
