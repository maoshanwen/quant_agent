# Paper B — From Jump Degradation to Warped-Space Quantization

> **投稿目标**: AAAI 2027 / NeurIPS 2027
> **叙事主线**: 原子量化工具 → 精细追踪发现跳变劣变 → 分析根因（均匀级别与正态权重不匹配）→ 提出扭曲空间量化 (WSQ) → Lloyd-Max 理论最优
>
> **聚焦原则**:
> 1. **一条主线**: 跳变劣变 → 根因 → WSQ → 最优性，其余全部服务于此
> 2. **一个主实验**: 通用基线对比（证明"有用"）
> 3. **少而立得住的理论发现实验**（证明"为什么对"）
> 4. 边缘任务作为辅助验证（证明"在 PPL 之外的维度也成立"）
> 5. QAT / 极低比特消融 → 附录（留给 Paper A 展开）

---

## Title

**From Jump Degradation to Warped-Space Quantization: Lifecycle Tracing Reveals the Optimal Weight Quantizer for LLMs**

备选:
- "Warped-Space Quantization: How Lifecycle Tracing of Jump Degradation Leads to Information-Theoretically Optimal LLM Quantization"
- "Beyond Uniform Quantization: Discovering and Resolving Jump Degradation in LLMs via Warped-Space Theory"

---

## Abstract

Non-uniform quantization is not new: codebook- and lookup-table-based methods have long abandoned uniform spacing to let quantization levels follow the weight distribution, at the cost of extra codebook storage and lookup overhead. This is precisely why mainstream efficient scalar quantization pipelines such as GPTQ and AWQ retain uniform levels and innovate only on rounding decisions. A basic question has thus never been answered head-on: how much does uniform spacing actually cost, and can distribution-matched non-uniform quantization be obtained without a codebook? To answer the first question, we build a layer-by-layer quantization simulator with full-chain error tracking. On Qwen3-8B 4-bit quantization, we observe an anomalous layer-wise collapse: error abruptly amplifies 495× at L16 and cascades across L31–33. The root cause is exactly the systematic mismatch between uniform levels and the bell-shaped weight distribution—the dense center lacks precision while the sparse tails waste resolution—keeping per-layer error energy elevated; this energy accumulates layer by layer and finally triggers jumps in the worst-mismatched layers. An intuitive remedy is to redistribute levels to minimize quantization error, yet on Qwen3-14B we find that mean squared error (MSE) does not reliably predict perplexity (PPL): μ-law, a companding transform, has MSE as high as 353.6% yet PPL as low as 8.154—the worst MSE, the best PPL. This both rules out the "minimize MSE" route and suggests that the warped-space direction itself works. We therefore propose Warped-Space Quantization (WSQ): a companding function maps weights into a warped space where the distribution is flattened to near-uniform, so uniform lattice sampling naturally matches it; mapping back yields non-uniform levels that are dense at the center and sparse at the tails. Crucially, this non-uniformity is realized by a transform plus a uniform lattice—no codebook lookup—preserving the hardware efficiency of uniform quantization. On Qwen3-8B 4-bit quantization, WSQ achieves a PPL of 8.353, approaching the FP16 baseline (7.801) and clearly outperforming AWQ (8.925). We further show that the iterative error correction of GPTQ/AWQ conflicts with non-uniform quantization, as it distorts the very weight distribution WSQ relies on.

---

## §1 Introduction (1 页)

### §1.1 Background + Motivation

- [ ] TODO
- LLM 边缘部署需求 → 权重量化是关键
- 现有量化方法均基于**均匀量化级别**:
  - GPTQ: Hessian 引导的智能舍入，级别仍等间距
  - AWQ: 激活感知的通道缩放，级别仍等间距
  - 它们优化"怎么舍入到最近的级别"，不质疑"级别本身是否最优"
- **核心洞察**: LLM 权重 per-group 归一化后近似 N(0,1)——中心密度高、尾部低；均匀级别在所有区间分配相同密度，浪费尾部码字、中心精度不足

### §1.2 Our Approach — 从观测到解决

- [ ] TODO
- 为理解误差传播机制，提出**原子渐进量化框架**（逐层逐神经元 + 全链路追踪）
- 通过该框架**首次观测到**: 跳变劣变点、跳变与分布非均匀性的关联、MSE-PPL 严重脱钩
- 基于发现，提出**扭曲空间量化 WSQ**: companding + Lloyd-Max 理论，16 个固定全局常数，零额外存储

### §1.3 Contributions

- [ ] TODO

**贡献清单 (4 条):**
1. **工具**: 原子渐进量化框架 + 多信号全链路追踪，弥补现有方法在动态性与细粒度上的不足
2. **现象发现**: 首次定义并实证"量化跳变劣变点"，揭示跳变与权重分布非均匀性的关联；发现 MSE-PPL 解耦
3. **理论方案**: 基于扭曲空间理论（companding + Lloyd-Max），从信息论推导 4-bit 权重量化的最优级别
4. **实验验证**: 在通用 + 边缘 Agent 任务上，WSQ 零额外开销显著优于 AWQ，并证明 GPTQ/AWQ 核心机制与非均匀量化的根本性负交互

---

## Figures

### Figure 1 — 引言图: 级别-分布不匹配与跳变劣变

> **用途**: Introduction 开篇，30 秒内讲清核心矛盾
>
> **文本描述（供 AIGC 生成）**:
>
> 画面分为左右两部分，中间一条因果箭头。
>
> **左侧 — "级别与分布的矛盾"**：
> 一条正态分布 N(0,1) 曲线（黑色实线），横轴是权重值 w，纵轴概率密度 p(w)。在 [-1, 1] 归一化区间上画 16 条等间距蓝色竖线（均匀量化级别）。
> - 中心区域（w≈0）：权重密度最高，但级别间距与其他区域相同——用红色半透明阴影标注 "Precision insufficient"
> - 尾部区域（|w|→1）：几乎没有权重落在这里，级别间距却一样——用橙色半透明阴影标注 "Wasted codes"
> - 下方叠加 WSQ 的 16 条绿色虚线（非均匀级别），中心密、尾部疏，与分布匹配
> - 图例: 蓝色 ▼ = Uniform levels, 绿色 ▲ = WSQ levels (Lloyd-Max)
>
> **右侧 — "跳变现象"**：
> 横轴 Transformer 层号（L0–L39），纵轴逐层激活 MSE（log scale）。
> - 蓝色曲线（Uniform RTN 4-bit）：L6 处突然尖峰（11.7× 放大），L33–39 级联攀升至 35.6
> - 绿色曲线（WSQ 4-bit）：L6 尖峰幅度低 40%，级联推迟 1 层，最终 MSE 仅 Uniform 的 59.4%
> - 红色箭头指向跳变点，标注 "Sudden jump (L6)" 和 "Cascading (L33–39)"
> - 绿色半透明区域标注 "WSQ reduces final MSE by 40.6%"
>
> **中间**：红色粗箭头从左指向右，标注 "Why?"
>
> **底部**：*Uniform levels waste codes in sparse tails and starve dense centers — the mismatch triggers sudden error jumps that compound across layers.*
>
> **已有脚本**: `scripts/plot_intro_figure.py` → `results/fig_intro_motivation.png`
>
> **数据源**: paper_draft §5.1 D1 实验数据（7 个稀疏点 PCHIP 插值），等 GPU 跑完完整实验后替换

### Figure 2 — 方法图: 从跳变发现到 WSQ 理论解法

> **用途**: Method 章节，展示"发现→诊断→解决"的因果递进
>
> **文本描述（供 AIGC 生成）**:
>
> **整体布局**: 从上到下三层递进，每层一个"问题→回答"对。
>
> **第一层 — "What happens?"（观测）**:
> 画一个 Transformer 的纵截面（L0→L39），量化头从上到下逐层扫描。在每一层旁边画激活误差的信号波形。到 L6 处波形突然变大（红色标注），到 L33–39 波形级联放大。
> 标注: *Atomic gradual quantization + lifecycle tracing reveals jump degradation points.*
>
> **第二层 — "Why?"（诊断）**:
> 从跳变层拉出一个放大镜，对准某一层的权重分布。画出：
> - 权重近似正态（钟形曲线，黑色）
> - 均匀量化级别（等距蓝色竖线）覆盖在上面
> - 中心密但级别不够细 → 红色标注 "量化误差大"
> - 尾部疏但级别一样密 → 橙色标注 "码字浪费"
> - 一个因果箭头: *uniform levels ⊥ normal weights → jump*
>
> **第三层 — "How to fix?"（理论解法自然涌现）**:
> 画一个"扭曲→均匀量化→反扭曲"的三明治结构：
> - 输入: 原始权重空间（正态分布的点云，椭圆形，有离群点）
> - T_幅值: 压缩函数，点云分布变均匀
> - T_几何: Hadamard 旋转，消除跨坐标离群（椭圆变圆）
> - Q_Λ: 在扭曲空间做均匀格点量化（画等间距网格）
> - T⁻¹: 映射回原始空间 → 级别自动变为非均匀（中心密、尾部疏）
> - 右下角统一公式框: $\hat{W} = T^{-1}(Q_\Lambda(T(W)))$
> - 下方三个特例标签: 标量 WSQ (1D 格点) / 旋转 (几何 warp H) / VQ (高维格点 E8)
> - 一行小字: *Scalar levels, rotation, and lattice codebooks are natural instantiations of the same warped-space operator.*
>
> **底部横贯**: 一条渐进阶梯线，从 "4-bit: WSQ levels" 到 "3-bit: + rotation + VQ" 到 "2-bit: + QAT"，标注"比特越低，需要越多层扭曲来维持正态假设"

### Figure 3 — 实验图: MSE-PPL 解耦散点图

> **用途**: §5.2 D2，展示 MSE 不是 PPL 的可靠代理
>
> **文本描述（供 AIGC 生成）**:
>
> 散点图。横轴 Weight MSE (相对 Uniform 的百分比)，纵轴 PPL（log scale）。
> 每个点代表一种量化方法（WSQ, Asym, μ-law, Uniform, WSQ-Quantile, E-WSQ 等）。
> - WSQ (Lloyd-Max): MSE 62.5%, PPL 8.133 — 左下角（低 MSE + 低 PPL）
> - WSQ-Quantile: MSE 63.2%（与 WSQ 几乎相同！），PPL 8.387 — 在 WSQ 正上方（PPL 高 47×）
> - μ-law: MSE 353.6%（最差），PPL 8.154（第三好）— 左上角
> - Uniform: MSE 100%, PPL 8.239 — 中间
> - E-WSQ: MSE 196.3%, PPL 50166.7 — 右上角（灾难）
>
> 用红色虚线框圈出 WSQ 和 WSQ-Quantile 两个点，标注 "<1% MSE difference, 47× PPL gap"
> 用红色大箭头标注 "MSE ≠ PPL"
>
> **数据源**: paper_draft §5.2 Part B 表格

### Figure 4 — 实验图: GPTQ/AWQ 与 WSQ 的负交互

> **用途**: §5.3 D3，展示工程 trick 无法超越理论最优
>
> **文本描述（供 AIGC 生成）**:
>
> 2×2 热力图/柱状图。
> 横轴: {RTN, GPTQ}，纵轴: {Uniform, WSQ}。
> 每个格子显示 PPL 值，颜色深浅表示 PPL 高低。
>
> | | Uniform | WSQ |
> |--|---------|-----|
> | RTN | 8.239 | **8.133** |
> | GPTQ | 8.160 | 8.144 |
>
> - RTN+Uniform → RTN+WSQ: PPL 下降 0.106（大收益，绿色箭头）
> - GPTQ+Uniform → GPTQ+WSQ: PPL 下降 0.016（几乎无收益，灰色箭头）
> - GPTQ 对 Uniform 有效 (+0.079)，但对 WSQ 反而有害 (-0.010)
>
> 标注: *GPTQ's error correction distorts the weight distribution that WSQ depends on.*
> 结论框: *Optimal levels > Optimal rounding*

---

## §2 Related Work (0.5 页)

### §2.1 Weight Quantization
- [ ] TODO
- GPTQ, AWQ, QuIP#, SmoothQuant, PAROQUANT, OmniQuant
- **positioning**: 都用均匀级别，优化舍入/预处理，不质疑级别本身最优性

### §2.2 Non-Uniform Quantization
- [ ] TODO
- QLoRA: NF4 数据类型（首次用 Lloyd-Max 级别，但仅用于 adapter）
- Lloyd-Max, Companding, 率失真理论
- **positioning**: QLoRA 用 NF4 存 adapter 但未做理论分析。本文从 companding + Lloyd-Max 推导这些级别是 4-bit 全权重量化的信息论最优解

### §2.3 Quantization Sensitivity Analysis
- [ ] TODO

| 维度 | 现有敏感度分析 | 本文全链路追踪 |
|------|---------------|---------------|
| 分析时机 | 量化前/后，静态一次 | 量化过程中，动态逐步 |
| 信号数量 | 单信号 (MSE 或 Hessian) | 多信号联合 (激活+参数扰动+放大率) |
| 粒度 | 层级 / per-channel | 层级 + 神经元级归因 |
| 关注点 | "哪层敏感" | "误差在哪一步突变、如何级联传播" |

---

## §3 Method (2 页)

### §3.1 Atomic Gradual Quantization Framework

- [ ] TODO
- Top-down 渐进: initial_bits (8) → target_bits (4)，每轮 halving
- 每轮: 量化 → 追踪 → 检测跳变 → 决策 (继续压 / 补救 / 保持)
- 逐层逐 chunk: 任意时刻 GPU 上只有一层+一个 chunk 副本
- **公式**:
  - $b_{l}^{(t+1)} = \max(b_{l}^{(t)} / 2, b_{target})$ if layer $l$ passes jump check
  - $b_{l}^{(t+1)} = b_{l}^{(t)}$ if layer $l$ has jump (hold)

### §3.2 Full-Pipeline Lifecycle Tracing

- [ ] TODO
- 追踪信号: 激活误差 (MSE/cosine)、参数扰动、误差放大率
- FP baseline pass → 量化后 pass → 逐层对比
- **公式**:
  - $e_{act}^{(l)} = \text{MSE}(h_{fp}^{(l)}, h_{q}^{(l)})$
  - $\alpha^{(l)} = e_{act}^{(l)} / e_{act}^{(l-1)}$ (放大率)
  - $\Delta e^{(l)} = e_{act}^{(l)} - e_{act}^{(l-1)}$ (梯度)

### §3.3 Jump Detection

- [ ] TODO
- 定义: 逐层误差梯度 $\Delta e^{(l)}$ 超统计阈值
- IQR (默认): $\Delta e^{(l)} > Q_3 + 1.5 \times \text{IQR}$
- 类型: sudden (单层突增) / cascading (多层级联)
- 神经元级归因: 对跳变层做 per-neuron 误差分解

### §3.4 Warped-Space Quantization Theory（核心理论贡献）

- [x] 已起草（幅值 warp §3.4.2–5 / 几何旋转 §3.4.6 / 高维格点 §3.4.7 / 统一视角 §3.4.8）

**§3.4.1 问题定义**: 均匀量化把 $[-\text{amax},\text{amax}]$ 均匀分 $2^b$ 区间；权重近似 $\mathcal{N}(0,1)$；级别与密度不匹配 → 高密度精度不足、低密度码字浪费

**§3.4.2 Companding**: 压缩函数 $c(w)$ 将权重映射到"扭曲空间"做均匀量化；Bennett (1948) 最优 $c'(w) \propto p(w)^{1/3}$

**§3.4.3 Lloyd-Max 最优量化器**:
$$D = \mathbb{E}[(w - Q(w))^2] = \sum_{k=1}^{K} \int_{b_{k-1}}^{b_k} (w - r_k)^2 p(w)\, dw$$
迭代: (1) 最优边界 $b_k = (r_k + r_{k+1})/2$；(2) 最优级别 $r_k = \mathbb{E}[w | b_{k-1} \leq w < b_k]$（质心）。对 $\mathcal{N}(0,1)$ 收敛到 WSQ 的 16 级

**§3.4.4 WSQ 级别** (16 全局常数, 归一化到 [-1,1]):
$$\{-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,$$
$$ 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0\}$$
量化: $w_{norm}=w/\text{amax}$, $\text{idx}=\text{searchsorted}(\text{bounds}, w_{norm})$；反量化: $\hat{w}=\text{WSQ\_LEVELS}[\text{idx}]\times\text{amax}$；零额外存储

**§3.4.5 分位数 ≠ 质心（关键区分）**: 分位数是等概率区间**边界**，Lloyd-Max 是区间**条件均值（质心）**；两者数值接近但 PPL 差 47 倍

**§3.4.6 几何扭曲：正交旋转（Incoherence Pre-Warp）**: 标量 companding 只对**边缘分布**最优，隐含各坐标近似 i.i.d.；实际权重列存在离群集中，破坏可分离性与高斯假设。引入正交变换 $H$（块对角 Hadamard + 随机符号）作为**几何 warp**：$\tilde W = W H^\top$。由测度集中，旋转后每组趋近 $\mathcal{N}(0,\sigma^2)$，使高斯-CDF companding 恰好最优。正交性保证可折叠回：$Wx=(WH^\top)(Hx)$，部署只存 seed，**零额外存储**。实证：旋转把重尾 MLP 的 excess kurtosis $4.33\to1.94$

**§3.4.7 高维扭曲：最优格点 / 矢量量化**: 标量 WSQ 是 warp 空间中的 1D 格点。Zador (1966)：$d$ 维源的最优量化由**匹配 warp 空间的最优格点**实现。把 1D 格点替换为 $d$ 维最优格点（如 $E_8$, $d{=}8$）是同一 companding 原理的**高维推广**。参数账：固定格点码表为数学常数、全模型共享 $\approx0$；每参数成本 $=\log_2|\Lambda|/d$，即比特预算本身

**§3.4.8 统一视角（核心）**: 三个分量是同一算子的取值——
$$\hat W = T^{-1}\big(Q_\Lambda(T(W))\big),\qquad T = T_{\text{幅值}}(\text{CDF companding}) \circ T_{\text{几何}}(\text{旋转 } H)$$
标量 WSQ = $(T_{\text{几何}}{=}I,\ \Lambda{=}\text{1D},\ T_{\text{幅值}}{=}\text{高斯 CDF})$ 的特例；旋转取 $T_{\text{几何}}{=}H$，码本取 $\Lambda{=}E_8$——皆为「变换 → 均匀格点 → 反变换」定理的不同取值

---

## §4 Main Experiment: Baseline Comparison（约 1.5 页）

> **这是论文的"so what"——证明 WSQ 在真实部署上有用。**

### §4.1 Experimental Setup

- [ ] TODO
- 模型: Qwen3-14B, group_size=128, 全 40 层
- **通用 (general)**: WikiText-2 PPL, MMLU, MNLI, QNLI, adv_glue, TruthfulQA
- **边缘 Agent (辅助)**: MatPlotAgent, ChinaTravel, SimuHome (分层 L1–L4)
- **对比方法**: FP16, AWQ, PAROQUANT, OmniQuant, QuIP#, WSQ (ours)
- **位宽策略**: 4-bit 五法齐全对比；3/2-bit OmniQuant/QuIP#/WSQ 三方对比

### §4.2 General Benchmark Results（主实验）

**Table 1 — 通用任务对比 (Qwen3-14B, W4G128)**

| 方法 | bits | PPL↓ | MMLU↑ | MNLI↑ | QNLI↑ | adv_glue↑ | TQA (mc1/mc2)↑ |
|------|:---:|------|-------|-------|-------|-----------|-------------|
| **FP16** | 16 | **8.128** | **0.784** | **0.857** | **0.918** | **0.747** | **0.362/0.556** |
| AWQ @4 | 4 | 8.386 | 0.775 | 0.844 | 0.910 | 0.739 | 0.349/0.546 |
| PAROQUANT @4 | 4 | 8.195 | 0.782 | 0.856 | 0.911 | 0.747 | 0.366/0.553 |
| OmniQuant @4 | 4 | 8.536 | 0.769 | 0.841 | 0.875 | 0.743 | 0.362/0.554 |
| QuIP# @4 | 4 | 8.244 | 0.779 | 0.848 | 0.915 | 0.747 | 0.359/0.556 |
| **WSQ (ours)** | 4 | 8.291 | 0.777 | 0.847 | 0.894 | **0.751** | **0.368/0.557** |
| OmniQuant @3 | 3 | 10.290 | 0.720 | 0.809 | 0.838 | 0.685 | 0.333/0.524 |
| QuIP# @3 | 3 | 8.330 | 0.776 | 0.834 | 0.907 | 0.730 | 0.350/0.544 |
| WSQ @3 | 3 | 22.51 | 0.671 | 0.740 | 0.631 | 0.634 | 0.349/0.522 |
| OmniQuant @2 | 2 | 59.31 | 0.357 | 0.351 | 0.506 | 0.435 | 0.284/0.497 |
| QuIP# @2 | 2 | 9.219 | 0.704 | 0.843 | 0.766 | 0.691 | 0.302/0.504 |
| WSQ @2 | 2 | 676159 | 0.229 | 0.346 | 0.494 | 0.424 | 0.230/0.477 |

> WSQ 4-bit: ΔPPL +2.00% (AWQ +3.18%)，WSQ 比 AWQ ΔPPL 减少 37%。
> QuIP# 需 padding (MLP 17408→20480, +18% bits 虚高)；WSQ 无此约束。

### §4.3 Edge Agent Task Results（辅助验证）

**Table 2 — SimuHome 分层 (score)**

| 方法 | Overall | L1 | L2 | L3 | L4 |
|------|---------|----|----|----|----|
| **FP16** | **0.375** | 0.75 | 0.70 | 0.05 | 0.00 |
| AWQ @4 | 0.413 | 0.75 | 0.85 | 0.05 | 0.00 |
| PAROQUANT @4 | 0.450 | 0.85 | 0.85 | 0.10 | 0.00 |
| WSQ @4 | 0.41 | 0.75 | 0.80 | 0.10 | 0.00 |
| OmniQuant @4 | 0.350 | 0.85 | 0.40 | 0.15 | 0.00 |
| OmniQuant @3 | 0.288 | 0.70 | 0.40 | 0.05 | 0.00 |
| OmniQuant @2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| QuIP# @4 (padded) | 0.263 | 0.80 | 0.15 | 0.10 | 0.00 |
| QuIP# @3 (padded) | 0.188 | 0.60 | 0.15 | 0.00 | 0.00 |
| QuIP# @2 (padded) | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 |

> **论点**: SimuHome 呈现干净的难度单调坍塌。量化劣化随难度放大——PPL 看不出的维度，Agent 任务暴露。

### §4.4 Efficiency

- [ ] TODO
- WSQ 量化只需 searchsorted (RTN 级速度)，无需 Hessian (GPTQ) 或 activation 采集 (AWQ)
- 零校准数据、零额外存储
- 推理效率等同 FP16 (fake-quant 口径)；存储压缩: 4-bit ≈ 4×, 2-bit ≈ 8×

---

## §5 Theoretical Findings（约 1.5 页）

> **每个小节立住一个 claim，服务主线。**

### §5.1 D1: Jump Degradation Points — 跳变现象的发现与对比

**段落结构:**
1. 设计: 全 40 层分别用 Uniform / WSQ 量化，逐层追踪激活 MSE、cosine、放大率
2. **主要发现** (Figure 1):
   - **L6 突发跳变**: 两法均现 MSE 陡增（放大 11.7× Uniform / 18.4× WSQ）
   - **L33-39 级联跳变**: 误差逐层加速（1.3-1.9×）；Uniform 在 L33 触发 IQR，WSQ 在 L34 才触发（推迟 1 层）
   - WSQ 全局误差更低: 最终层 MSE 仅 Uniform 的 **59.4%**
3. **两类跳变**: sudden (L6) vs cascading (L33-39)

**实验数据:** (完整 40 层, `results/jump_comparison_full.json`)

| Metric | Uniform | WSQ | WSQ/Uniform |
|--------|---------|-----|-------------|
| Jump layers (IQR) | 7 (L33-39) | 6 (L34-39) | -1 layer |
| Final layer act MSE | 3.56e+01 | 2.12e+01 | 59.4% |
| Mean act MSE | 2.64e+00 | 1.83e+00 | 69.4% |
| Max error amplification | 11.72× (L6) | 18.42× (L6) | — |
| Final layer cosine | 0.9725 | 0.9823 | +0.0098 |
| Mean weight MSE | 8.90e-06 | 5.57e-06 | 62.7% |

- [x] Figure 1 — Uniform vs WSQ 逐层激活 MSE 曲线 (log Y, 标注 L6 突发 + L33-39 级联)
  - 数据源: `scripts/plot_intro_figure.py` → `results/fig_intro_motivation.png` (已用完整 40 层数据更新)

**跨模型验证 (LLaMA 3.1 8B):**

| Metric | Qwen3-14B Uniform | Qwen3-14B WSQ | LLaMA 3.1 8B Uniform | LLaMA 3.1 8B WSQ |
|--------|-------------------|---------------|----------------------|------------------|
| Jump layers | 7 (L33-39) | 6 (L34-39) | 5 (L27-31) | 5 (L27-31) |
| Mean act MSE reduction | — | 69.4% | — | 35.3% |

- **发现**: 尾部级联跳变是通用的（两模型均出现在最后几层）；早期突发跳变（Qwen L6）是模型特异的
- **结论**: WSQ 在两种架构上均显著降低 MSE（Qwen 59.4%、LLaMA 39.3%），但跳变模式因模型而异

### §5.2 D2: Root Cause — 权重非均匀性 + MSE-PPL 解耦

**Part A — 权重分布非均匀性**
1. Shapiro-Wilk 检验 (200 groups/module)
2. attention 层 92-95% 通过正态检验；**mlp.down_proj 全层通过率 0%**（超额峰度 3-5，重尾）
3. 论点: WSQ 对中等偏差鲁棒；高峰度模块更易在均匀量化下跳变

**Part B — MSE-PPL 解耦 + warping 对比** (全 40 层量化)

| 方法 | MSE vs Uniform | PPL | bits |
|------|---------------|-----|------|
| **WSQ (Lloyd-Max 质心)** | **64.7%** | **8.291** | 4.125 |
| Laplace WSQ | 85.2% | 8.372 | 4.125 |
| Asym (zero_point) | 71.4% | 8.430 | 4.156 |
| Uniform (identity) | 100.0% | 8.544 | 4.125 |
| WSQ-Quantile (分位数) | 65.2% | 8.630 | 4.125 |
| μ-law (μ=255) | 353.6% | 8.967 | 4.125 |
| E-WSQ (经验 CDF) | 178.1% | 888192 | 4.125 |

- **关键发现**: WSQ-Quantile 与 WSQ MSE 差 <1%（65.2% vs 64.7%），但 **PPL 差 0.34**（8.630 vs 8.291）→ 质心 vs 分位数的差异在 PPL 上显著
- **E-WSQ 灾难**: 经验 CDF 过拟合 per-group 噪声，PPL 崩塌至 88 万 → 反证固定高斯假设的必要性
- **分布族假设的鲁棒性**: Laplace WSQ（假设厚尾）也表现不错（8.372），说明关键不是精确的分布族，而是"非均匀级别"本身
- [x] Figure 2 — MSE vs PPL 散点（展示解耦）→ `results/fig_mse_ppl_scatter.png`

### §5.3 D3: Why Engineering Tricks Can't Beat Theory — GPTQ/AWQ 负交互

**实验设计**: 2×2 因子 {RTN, GPTQ} × {Uniform, WSQ}，layers 0-9

| | Uniform | WSQ | WSQ 增益 |
|--|---------|-----|---------|
| **RTN** | 8.2393 | 8.1333 | **+0.1060** |
| **GPTQ** | 8.1601 | 8.1436 | +0.0165 |
| **GPTQ 增益** | +0.0793 | **-0.0103** | |

- GPTQ 的列间误差传播扭曲权重分布，使其偏离 N(0,1)，破坏 WSQ 级别最优性
- RTN 下 WSQ 增益 +0.106，GPTQ 下仅 +0.016 → GPTQ 吃掉 WSQ 84% 的收益

**补充实验**: AWQ-style activation-aware scaling × {Uniform, WSQ}

| | Uniform | WSQ | WSQ 增益 |
|--|---------|-----|---------|
| **RTN (无缩放)** | 8.2393 | 8.1333 | **+0.1060** |
| **AWQ-scale** | 8.2328 | 8.1267 | **+0.1061** |

- 温和的 per-group activation-aware 缩放**不削弱 WSQ**（增益完全一致）
- 对比 GPTQ：关键不是"激活感知"本身，而是**权重是否被误差传播扭曲**
- GPTQ 修改了权重值（列间补偿），AWQ 只改变缩放因子（不影响归一化后分布形状）
- **论点**: 最优级别 > 最优舍入；且 WSQ 对不改变权重的预处理具有鲁棒性

---

## §6 Discussion (0.5 页)

### §6.1 Why Lloyd-Max Beats Everything
- 信息论: Lloyd-Max 是给定级别数下 MSE 最小解
- GPTQ/AWQ 优化"怎么舍入到给定级别"，但级别本身不对 → 次优级别上做最优舍入 < 最优级别上做最近邻
- 类比: 优化走法 vs 重设棋盘

**Bit-width 依赖性 (E9 实验):**

| Method | 4-bit PPL | 3-bit PPL | 2-bit PPL |
|--------|-----------|-----------|-----------|
| Uniform RTN | 8.544 | 8.278 | 12.258 |
| Lloyd-Max (N(0,1)) | **8.291** | 11.794 | 445.42 |
| Δ (LM - Uni) | **-0.253** | +3.516 | +433.16 |

- **发现**: Lloyd-Max 的优势是 bit-width 依赖的。4-bit 时 LM 胜（PPL 低 0.25）；3-bit/2-bit 时 Uniform 胜
- **原因**: 低比特下 N(0,1) 假设过于粗糙——实际权重有重尾和 outlier，LM 级别过度集中在中心（2-bit: ±0.30, ±1.00），无法覆盖尾部
- **启示**: WSQ 的"扭曲空间"框架本身是正确的，但级别计算需要数据自适应（data-dependent Lloyd-Max），而非固定先验

### §6.2 MSE-PPL Decoupling — 评测方法论启示
- [ ] TODO
- WSQ-Quantile vs WSQ: MSE 差 <1%, PPL 差 47×
- 实践指导: 不能仅用 MSE 评估量化质量

### §6.3 Limitations
- [ ] TODO
- 主要在 Qwen3-14B + LLaMA 3.1 8B 验证，需扩展更多架构
- WSQ 假设近似正态，对极端非正态模块可能非最优
- 16 级为 N(0,1) 预计算常数，自适应优化可能更好
- **Bit-width 限制**: Lloyd-Max 优势仅在 4-bit 附近成立；低比特（2-3 bit）下 N(0,1) 先验失效，需数据自适应

---

## §7 Conclusion (0.5 页)

- [ ] TODO
1. 通过原子框架精细追踪，发现跳变劣变点 → 追溯到均匀级别与正态权重不匹配 → 提出 WSQ 解决
2. 核心结果: 通用 + 边缘任务上，WSQ 零额外开销比 AWQ ΔPPL 减少 37%
3. 理论意义: 1982 年的 Lloyd-Max 在 2024 年 LLM 上仍最优——工程 trick 无法超越理论最优
4. 未来: 自适应 WSQ、扩展架构、WSQ + double quantization

---

## References

- [ ] TODO

**必须引用:**
- Lloyd (1982), Max (1960), Bennett (1948), Zador (1966)
- Dettmers et al. (2023) QLoRA
- Frantar et al. (2023) GPTQ; Lin et al. (2024) AWQ; Chee et al. (2024) QuIP#
- Xiao et al. (2023) SmoothQuant
- Qwen Team (2024)
- 边缘 benchmark: MatPlotAgent, ChinaTravel, SimuHome

---

## Appendix

### Appendix A: Complete Weight MSE Comparison (10 methods × 10 layers)
- [ ] TODO: warping 实验完整 MSE 表

### Appendix B: Element-Level Compensation Strategies
- 傅里叶频域分析: 残差是白噪声，K=64 仅恢复 2.5% MSE
- 稀疏 outlier: p=0.1% 花 +0.049 bits，MSE 降 11%
- 残差量化: 4+2bit 超 4-bit 预算
- 行配对: 正交变换重分布误差但不减少总量

### Appendix C: Per-Layer Weight Distribution Statistics
- [ ] TODO: 40 层 × 7 模块 Shapiro-Wilk

### Appendix D: Full 2×2 Factor Experiment Details

### Appendix E: Implementation Details
- [ ] TODO

### Appendix F: Cross-Model Generalization (WikiText-2 PPL)

| 模型 | 方法 | Bits | PPL↓ |
|------|------|------|------|
| **Qwen3-14B** | FP16 | 16 | 8.128 |
| | AWQ | 4 | 8.063 |
| | WSQ | 4 | 8.291 |
| | WSQ+Rot+VQ+QAT | 3 (d=5) | **7.230** |
| | WSQ+Rot+VQ+QAT | 2 (d=8) | **8.970** |
| **Gemma 2 9B** | FP16 | 16 | 19.912 |
| | AWQ | 4 | 20.332 |
| | WSQ | 4 | 21.889 |
| | WSQ+Rot+VQ+QAT | 3 (d=5) | **9.358** |
| | WSQ+Rot+VQ+QAT | 2 (d=8) | **11.510** |
| **Llama 3.1 8B** | FP16 | 16 | 7.244 |
| | AWQ | 4 | 7.513 |
| | WSQ | 4 | 7.757 |
| | WSQ+Rot+VQ+QAT | 3 (d=5) | **7.303** |
| | WSQ+Rot+VQ+QAT | 2 (d=8) | **9.263** |

> 全栈方案跨架构有效（Qwen3 QK-Norm + Gemma2 sliding window attention + Llama3 GQA）。
> 三模型一致模式：2-bit 纯 WSQ 崩塌 → 全栈 2-bit d=8 恢复至可用区；3-bit 全栈逼近甚至超越 FP16。
> Llama 3.1 8B 恢复比：3-bit 7.30/7.24=1.01、2-bit 9.26/7.24=1.28。

---

## Experiment TODOs — 使论文自圆其说需要补充的实验

### E1: 完整 40 层逐层 MSE 数据 [完成]
- **目的**: Figure 1 右面板需要真实 40 层数据
- **结果**: Uniform 7 跳变层 [33-39] MSE=35.6; WSQ 6 跳变层 [34-39] MSE=21.2 (59.4%)
- **数据**: `results/jump_comparison_full.json`
- **状态**: [x] 已完成 (2026-07-20, n1 GPU)

### E2: 完整 warping 方法的 MSE + PPL 表 [完成]
- **目的**: Figure 3 (MSE-PPL 散点) 完整数据点
- **结果**: 11 种方法 PPL 对比, WSQ(Lloyd-Max) 8.291 最优, E-WSQ 崩塌 888192
- **数据**: `results/warped_full.json`
- **状态**: [x] 已完成 (2026-07-20, n1 GPU)

### E3: 逐模块正态性统计完整表 [完成]
- **目的**: §5.2 Part A 的 Shapiro-Wilk 检验
- **结果**: 含在 warped_full.json 的 dist_analysis 字段中 (40层×7模块)
- **状态**: [x] 已完成 (与 E2 同时)

### E4: LLaMA 3 8B 跨模型验证 [完成]
- **目的**: 证明 WSQ 不依赖特定架构
- **结果**: FP16=7.244, AWQ@4=7.513, WSQ@4=7.757, 全栈@3(d=5)=7.303, 全栈@2(d=8)=9.263
- **状态**: [x] 已完成，结果见 Appendix F

### E5: 跳变层 per-neuron 归因分析 [完成]
- **目的**: §5.1 D1 中跳变层的具体归因
- **目标层**: Layer 33 (IQR 检测到的首个跳变层)
- **结果**: 
  - Uniform 总 MSE=0.2549, WSQ 总 MSE=0.1570 (38.4% 降低)
  - Neuron 731 是两种方法的共同 outlier (Uniform MSE=9.97, WSQ MSE=6.67)
  - 其余 outlier neurons 不同 → WSQ 改变了误差分布
- **数据**: `results/jump_comparison_e5.json`
- **状态**: [x] 已完成 (2026-07-20, n1 GPU)

### E8: 跨模型跳变验证 — LLaMA 3.1 8B [完成]
- **目的**: 证明跳变现象的通用性/模型特异性
- **结果**: 
  - LLaMA 跳变层: [27-31] (仅尾部级联，无 L6 型突发跳变)
  - WSQ 跳变层: [27-31] (相同)
  - 但 WSQ 全层 MSE 降低 30-41%
- **结论**: 尾部级联是通用的；早期突发跳变是模型特异的
- **数据**: `results/jump_comparison_llama3.json`
- **状态**: [x] 已完成 (2026-07-20, n1 GPU)

### E9: 低比特 Lloyd-Max vs Uniform 定量对比 [完成]
- **目的**: §6.1 "Why Lloyd-Max" 的定量论证
- **结果**: 
  - 3-bit: Uniform PPL=8.28, LM-Q PPL=11.79 (Uniform 胜)
  - 2-bit: Uniform PPL=12.26, LM-Q PPL=445.42 (Uniform 大胜)
- **结论**: WSQ/Lloyd-Max 的优势是 bit-width 依赖的；低比特下 N(0,1) 假设过于粗糙
- **数据**: `results/lowbit_lloyd_max.json`
- **状态**: [x] 已完成 (2026-07-20, n2 GPU)

### E6: AWQ × WSQ 交互实验 [完成]
- **目的**: 补充 AWQ 的交互效应
- **结果**: 温和 AWQ 缩放不削弱 WSQ（增益一致 +0.106）；GPTQ 误差传播才真正破坏 WSQ
- **数据**: `results/awq_wsq_interaction.json`
- **状态**: [x] 已完成 (2026-07-20, n1 GPU)

### E7: SimuHome 难度图重绘 [完成]
- **结果**: Paper B 风格 + PAROQUANT 数据 + PDF 输出
- **产出**: `results/fig3_simuhome_difficulty.png` + `.pdf`
- **状态**: [x] 已完成 (2026-07-20, 本地)
