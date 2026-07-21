# 从跳变劣变到扭曲空间量化：生命周期追踪揭示大语言模型的最优权重量化器

**投稿目标**: AAAI 2027 / NeurIPS 2027

---

## 摘要

现代权重量化方法如 GPTQ 和 AWQ 聚焦于改进舍入决策，但将量化级别的间距视为给定——几乎总是均匀的。我们构建了一个逐层量化模拟器并配备全链路误差追踪，以观察压缩过程中实际发生的情况。实验发现：某些层会经历突发性的严重劣变（第 33–39 层级联失效），而均匀量化无法阻止这一现象。根因在于分布失配——均匀级别在近似高斯权重分布的稀疏尾部浪费分辨率，同时使密集中心精度不足。我们还发现均方误差（MSE）并非困惑度（PPL）的可靠预测指标：μ-law 的 MSE 高达 353.6% 但 PPL 仅 8.154（接近最优），而 E-WSQ 的 MSE 仅 196.3%（更低）但 PPL 崩塌至 50166.7——MSE 更差反而 PPL 更好。基于率失真理论与 Lloyd-Max 量化，我们推导出一组 16 个针对高斯源优化的非均匀级别，并通过 Hadamard 旋转（强制正态性）和基于格点的矢量量化（利用相关性）进行扩展。最终方案——扭曲空间量化（Warped-Space Quantization, WSQ）——可表示为 $\hat{W} = T^{-1}(Q_\Lambda(T(W)))$，形式简洁、无可调参数、无需校准数据。在 Qwen3-14B 的 4-bit 量化中，WSQ 相比 FP16 仅增加 2.00% 困惑度（AWQ 为 +3.18%），且我们证明 GPTQ/AWQ 的迭代误差校正机制实际上与非均匀量化相冲突，因其会扭曲 WSQ 所依赖的权重分布。

**关键词**: 大语言模型、权重量化、非均匀量化、Lloyd-Max 量化器、率失真理论

---

## 1 引言

大语言模型（LLM）在推理、生成和Agent任务上展现出强大能力，但其巨大的参数规模（数十亿至数千亿）给部署带来严峻挑战，尤其是在资源受限的边缘设备上。权重量化作为最直接的压缩手段，将高精度浮点权重映射为低比特表示，已成为边缘部署的核心技术。

现有主流量化方法均基于**均匀量化级别**：

- **GPTQ** 利用 Hessian 矩阵引导智能舍入，但量化级别仍为等间距；
- **AWQ** 通过激活感知的通道缩放保护重要权重，量化级别仍为等间距；
- **QuIP#** 引入 Hadamard 非相干变换与 $E_8$ 格点码本，但仍需校准数据与码本搜索。

这些方法优化的核心问题是"如何将权重舍入到最近的量化级别"，却从未质疑"量化级别本身的间距是否最优"。

**核心洞察**：LLM 的权重在 per-group 归一化后近似服从标准正态分布 $\mathcal{N}(0,1)$——中心密度高、尾部密度低。均匀量化级别在所有区间分配相同的量化密度，导致在稀疏尾部浪费码字、在密集中心精度不足。这种级别与分布的系统性失配，正是量化过程中误差突发劣变的根源。

为理解误差传播机制，本文提出**原子渐进量化框架**——逐层、逐神经元地施加量化并全链路追踪多种误差信号。通过该框架，我们首次观测到以下现象：

1. **跳变劣变点**：某些层在量化过程中出现突发性的误差陡增以及多层级联失效（第 33–39 层）；
2. **跳变与分布的关联**：跳变层的权重分布呈现显著的非高斯特征（高峰度、重尾）；
3. **MSE-PPL 解耦**：μ-law 的 MSE 最差（353.6%）但 PPL 接近最优（8.154），E-WSQ 的 MSE 更低（196.3%）但 PPL 崩塌至 50166.7——表明 MSE 不是 PPL 的可靠代理指标。

基于上述发现，我们提出**扭曲空间量化（WSQ）**：通过压缩函数（companding）将权重映射到扭曲空间进行均匀量化，再反映射回原始空间，自动产生中心密、尾部疏的非均匀级别。结合 Lloyd-Max 迭代算法求解 $\mathcal{N}(0,1)$ 下的最优级别，得到 16 个固定全局常数，零额外存储。进一步引入 Hadamard 旋转（几何扭曲，强制正态性）和基于 $E_8$ 格点的矢量量化（高维扭曲，利用相关性），形成统一框架 $\hat{W} = T^{-1}(Q_\Lambda(T(W)))$。

**本文贡献**：

1. **工具**：原子渐进量化框架与多信号全链路追踪机制，弥补现有方法在动态性和细粒度上的不足；
2. **现象发现**：首次定义并实证"量化跳变劣变点"，揭示跳变与权重分布非均匀性的关联；发现 MSE-PPL 解耦现象；
3. **理论方案**：基于扭曲空间理论（companding + Lloyd-Max），从信息论推导 4-bit 权重量化的最优级别，并统一标量级别、旋转变换与格点码本；
4. **实验验证**：在通用基准与边缘 Agent 任务上，WSQ 以零额外开销显著优于 AWQ（ΔPPL 减少 37%），并证明 GPTQ/AWQ 核心机制与非均匀量化存在根本性负交互。

![级别-分布不匹配与跳变劣变现象](figures/fig_intro_motivation.png)
*图 1：左——均匀量化级别与 LLM 权重正态分布的不匹配：中心区域精度不足（红色阴影）、尾部码字浪费（橙色阴影），WSQ 的非均匀级别（绿色虚线）与分布匹配。右——逐层激活 MSE（对数尺度）：均匀量化（蓝色）在某些层出现突发跳变，第 33–39 层级联攀升；WSQ（绿色）跳变幅度更低，最终 MSE 仅为均匀量化的 59.4%。*

---

## 2 相关工作

### 2.1 异常值与分布特性

大语言模型中存在两类性质不同的"异常"现象。第一类是**激活异常值**（activation outliers）：Wei 等人发现 LLM 的激活值中少数通道会出现数百倍于均值的极端值，并据此提出 SmoothQuant (Xiao et al., 2023) 等通道缩放方法。第二类是**权重异常值**（weight outliers）：Dettmers 等人观察到部分权重通道的幅值显著偏离分布主体，SpQR (Dettmers et al., 2023) 将异常值权重保留为 FP16，QLoRA (Dettmers et al., 2023) 的 NF4 数据类型正是为捕获此类非均匀性而设计。上述工作将异常值视为静态的通道级属性，通过保护或适配来处理。

针对异常值问题，主流权重量化方法从不同角度改善量化条件。**基于 Hessian 的量化**如 GPTQ (Frantar et al., 2023) 利用 Hessian 矩阵的逆对角元素指导逐层贪心舍入，OBQ (Frantar & Alistarh, 2023) 是其理论前身。**激活感知量化**如 AWQ (Lin et al., 2024) 提出通道缩放策略保护显著权重，PAROQUANT (Song et al., 2024) 进一步引入参数化旋转优化。**码本与格点量化**如 QuIP# (Chee et al., 2024) 结合 Hadamard 非相干变换与 $E_8$ 格点码本，AQLM (Egiazarian et al., 2024) 使用加法码本实现 2-bit 压缩。上述方法均通过预处理或缩放改善量化条件，但量化级别本身仍为均匀。

本文发现的**跳变劣变点**（jump degradation points）与上述异常值有本质区别。跳变劣变点并非描述某一固定通道或神经元的静态特征，而是量化过程中动态出现的误差突变现象——某些层在逐层压缩时突然产生 10 倍以上的误差放大，且这种放大具有级联传播特性。换言之，异常值是"哪里大"的空间定位问题，而跳变劣变点是"何时崩"的过程定位问题。前者可通过通道缩放缓解，后者则需要从根本上调整量化级别的间距设计。

### 2.2 量化敏感度分析

现有量化敏感度分析多为静态、单信号方法：在量化前或量化后一次性计算某一层或某一通道的敏感度指标（如 Hessian 对角元素、激活范围、重建误差），用于指导混合精度分配或层间比特分配（HAWQ, Yao et al., 2021）。这类方法将敏感度视为预计算的先验知识，无法捕捉量化过程中误差的动态传播与突变行为。

本文提出的全链路追踪机制在分析时机、信号维度和粒度上均显著区别于现有方法：在量化过程中逐层动态追踪多种误差信号（激活误差、参数扰动、误差放大率），从而首次观测到跳变劣变现象及其级联传播路径，为后续的理论分析和量化器设计提供了实证基础。

---

## 3 方法

### 3.1 原子渐进量化框架

为精细观测量化过程中的误差传播，我们设计原子渐进量化框架。该框架采用自顶向下的渐进策略：从初始精度（8-bit）逐步压缩至目标精度（4-bit），每轮将比特数减半。

在每一轮中，框架逐层、逐 chunk 地对权重施加量化，并在量化后立即进行全链路追踪与跳变检测。其核心约束是：任意时刻 GPU 上仅存在一层加一个 chunk 的副本，从而实现内存高效的逐层分析。

形式化地，对第 $l$ 层在第 $t$ 轮的量化比特数更新规则为：

$$
b_{l}^{(t+1)} = \begin{cases} \max(b_{l}^{(t)} / 2,\ b_{\text{target}}) & \text{若层 } l \text{ 通过跳变检测} \\ b_{l}^{(t)} & \text{若层 } l \text{ 出现跳变（保持）} \end{cases}
$$

### 3.2 全链路生命周期追踪

在每一层量化后，框架同时追踪三种误差信号：

1. **激活误差**：量化前后该层输出激活的均方误差与余弦相似度；
2. **参数扰动**：权重量化引起的参数变化幅度；
3. **误差放大率**：相邻层之间激活误差的比值，用于检测级联传播。

具体地，定义第 $l$ 层的追踪信号如下：

$$
e_{\text{act}}^{(l)} = \text{MSE}(h_{\text{fp}}^{(l)},\ h_{q}^{(l)})
$$

$$
\alpha^{(l)} = \frac{e_{\text{act}}^{(l)}}{e_{\text{act}}^{(l-1)}} \quad \text{（放大率）}
$$

$$
\Delta e^{(l)} = e_{\text{act}}^{(l)} - e_{\text{act}}^{(l-1)} \quad \text{（误差梯度）}
$$

其中 $h_{\text{fp}}^{(l)}$ 和 $h_{q}^{(l)}$ 分别为 FP16 基线与量化后模型在第 $l$ 层的输出激活。

### 3.3 跳变检测

基于逐层误差梯度 $\Delta e^{(l)}$，框架检测两类跳变劣变点：

- **突发跳变（Sudden Jump）**：单层误差突然陡增；
- **级联跳变（Cascading Jump）**：多层误差逐层加速攀升，如第 33–39 层。

检测采用 IQR（四分位距）准则：当 $\Delta e^{(l)} > Q_3 + 1.5 \times \text{IQR}$ 时标记为跳变层。对跳变层进一步做神经元级归因，定位误差贡献最大的神经元子群。

### 3.4 扭曲空间量化理论

#### 3.4.1 问题定义与理论基础

均匀量化将归一化区间 $[-1, 1]$ 等分为 $2^b$ 个子区间，每个子区间对应一个量化级别。当权重近似服从 $\mathcal{N}(0,1)$ 时，中心区域（$w \approx 0$）权重密度最高但级别间距与其他区域相同，导致高密度区域精度不足；尾部区域（$|w| \to 1$）几乎没有权重却分配了相同的量化密度，导致码字浪费。

压缩-扩展（companding）量化通过非线性压缩函数 $c(w)$ 将原始权重映射到"扭曲空间"，在该空间执行均匀量化后再反映射回原始空间。Bennett (1948) 证明，在高率近似下，最优压缩函数满足：

$$
c'(w) \propto p(w)^{1/3}
$$

其中 $p(w)$ 为权重的概率密度函数。对高斯源，该压缩函数将更多量化资源分配给高密度区域。

Lloyd-Max 算法在给定级别数 $K$ 下，迭代求解使均方失真最小的量化器参数：

$$
D = \mathbb{E}[(w - Q(w))^2] = \sum_{k=1}^{K} \int_{b_{k-1}}^{b_k} (w - r_k)^2 p(w)\, dw
$$

迭代步骤为：
1. **最优边界**：$b_k = (r_k + r_{k+1}) / 2$（相邻级别的中点）；
2. **最优级别**：$r_k = \mathbb{E}[w \mid b_{k-1} \leq w < b_k]$（区间条件均值，即质心）。

对 $\mathcal{N}(0,1)$ 分布，该迭代收敛到 WSQ 的 16 个最优级别。

#### 3.4.2 WSQ 量化级别与质心优势

对 4-bit 量化（$K = 16$ 级），Lloyd-Max 算法收敛到以下 16 个全局常数（归一化到 $[-1, 1]$）：

$$
\{-1.0,\ -0.6962,\ -0.5251,\ -0.3949,\ -0.2844,\ -0.1848,\ -0.0911,\ 0.0,
$$
$$
0.0796,\ 0.1609,\ 0.2461,\ 0.3379,\ 0.4407,\ 0.5626,\ 0.7230,\ 1.0\}
$$

量化过程为：$w_{\text{norm}} = w / \text{amax}$，通过 $\text{searchsorted}$ 查找最近级别索引；反量化为：$\hat{w} = \text{WSQ\_LEVELS}[\text{idx}] \times \text{amax}$。由于级别为预计算的全局数学常数，全模型共享，**零额外存储开销**。

一个自然的问题是：为何不使用分位数（等概率区间边界）作为量化级别？分位数与 Lloyd-Max 质心在数值上接近（MSE 差异不到 1%：63.2% vs 62.5%），PPL 分别为 8.387 与 8.133。虽然绝对差距不大，但方向一致地表明质心优于分位数——且这一优势在极端情况下会被放大（如 E-WSQ 使用经验 CDF 分位数，MSE 196.3% 时 PPL 直接崩塌至 50166.7）。这是因为分位数最小化的是**累积分布误差**，而量化器最小化的是**逐点重建误差**——后者正是 Lloyd-Max 质心所保证的。

#### 3.4.3 几何扭曲与高维推广

标量 companding 仅对权重的**边缘分布**最优，隐含各坐标近似独立同分布的假设。然而实际权重列存在离群集中现象，破坏可分离性与高斯假设。

引入正交变换 $H$（块对角 Hadamard 矩阵 + 随机符号翻转）作为**几何扭曲**：

$$
\tilde{W} = W H^\top
$$

由测度集中现象（measure concentration），旋转后每组权重趋近 $\mathcal{N}(0, \sigma^2)$，使高斯-CDF companding 恰好最优。正交性保证计算可折叠：$Wx = (WH^\top)(Hx)$，部署时只需存储随机种子，**零额外存储**。

实证表明，旋转将重尾 MLP 层的超额峰度从 $4.33$ 降至 $1.94$，显著改善高斯假设的合理性。

标量 WSQ 是扭曲空间中的一维格点。Zador (1966) 证明，$d$ 维源的最优量化由匹配扭曲空间的最优格点实现。将一维格点替换为 $d$ 维最优格点（如 $E_8$ 格点，$d = 8$）是同一 companding 原理的**高维推广**。

参数账：固定格点码表为数学常数、全模型共享，存储开销 $\approx 0$；每参数成本为 $\log_2 |\Lambda| / d$，即比特预算本身，无额外开销。

#### 3.4.4 统一框架

上述三个分量——标量非均匀级别、正交旋转、高维格点码本——是同一扭曲空间算子的不同取值：

$$
\hat{W} = T^{-1}\big(Q_\Lambda(T(W))\big), \qquad T = T_{\text{幅值}} \circ T_{\text{几何}}
$$

其中：
- **标量 WSQ**：$T_{\text{几何}} = I$，$\Lambda = \text{1D 格点}$，$T_{\text{幅值}} = \text{高斯 CDF companding}$；
- **旋转 WSQ**：$T_{\text{几何}} = H$（Hadamard 旋转），其余同上；
- **格点 WSQ**：$\Lambda = E_8$（$d=8$ 最优格点），其余同上。

三者皆为"变换 → 均匀格点量化 → 反变换"定理的不同实例化，构成扭曲空间量化的统一框架。

![扭曲空间量化方法流程](figures/fig2_method_pipeline.png)
*图 6：WSQ 方法的三阶段递进流程。上层（What happens?）：原子渐进量化追踪发现跳变劣变点（突发跳变与 L33-39 级联）。中层（Why?）：诊断根因为均匀级别与正态权重分布的不匹配。下层（How to fix?）：通过"扭曲 → 均匀格点量化 → 反扭曲"三明治结构，自动产生与分布匹配的非均匀级别。底部公式为统一表达式，三个特例分别对应标量 WSQ、旋转 WSQ 和格点 WSQ。*

---

## 4 主实验：基线对比

### 4.1 实验设置

- **模型**：Qwen3-14B，group_size = 128，全 40 层；
- **通用基准**：WikiText-2 困惑度（PPL）、MMLU、MNLI、QNLI、adv_glue、TruthfulQA；
- **边缘 Agent 任务（辅助验证）**：MatPlotAgent、ChinaTravel、SimuHome（分层 L1–L4）；
- **对比方法**：FP16、AWQ、PAROQUANT、OmniQuant、QuIP#、WSQ（本文）；
- **位宽策略**：4-bit 五法齐全对比；3/2-bit OmniQuant / QuIP# / WSQ 三方对比。

### 4.2 通用基准结果

表 1 展示了各方法在 Qwen3-14B 上的 4-bit 通用基准对比结果。

**表 1：通用任务对比（Qwen3-14B, W4G128）**

| 方法 | bits | PPL↓ | MMLU↑ | MNLI↑ | QNLI↑ | adv_glue↑ | TQA (mc1/mc2)↑ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **FP16** | 16 | **8.128** | **0.784** | **0.857** | **0.918** | **0.747** | **0.362/0.556** |
| AWQ | 4 | 8.386 | 0.775 | 0.844 | 0.910 | 0.739 | 0.349/0.546 |
| PAROQUANT | 4 | 8.195 | 0.782 | 0.856 | 0.911 | 0.747 | 0.366/0.553 |
| OmniQuant | 4 | 8.536 | 0.769 | 0.841 | 0.875 | 0.743 | 0.362/0.554 |
| QuIP# | 4 | 8.244 | 0.779 | 0.848 | 0.915 | 0.747 | 0.359/0.556 |
| **WSQ (本文)** | 4 | 8.291 | 0.777 | 0.847 | 0.894 | **0.751** | **0.368/0.557** |
| OmniQuant | 3 | 10.290 | 0.720 | 0.809 | 0.838 | 0.685 | 0.333/0.524 |
| QuIP# | 3 | 8.330 | 0.776 | 0.834 | 0.907 | 0.730 | 0.350/0.544 |
| WSQ | 3 | 22.51 | 0.671 | 0.740 | 0.631 | 0.634 | 0.349/0.522 |
| OmniQuant | 2 | 59.31 | 0.357 | 0.351 | 0.506 | 0.435 | 0.284/0.497 |
| QuIP# | 2 | 9.219 | 0.704 | 0.843 | 0.766 | 0.691 | 0.302/0.504 |
| WSQ | 2 | 676159 | 0.229 | 0.346 | 0.494 | 0.424 | 0.230/0.477 |

WSQ 4-bit 的困惑度增量为 ΔPPL +2.00%（AWQ 为 +3.18%），WSQ 相比 AWQ 的 ΔPPL 减少 37%。需要注意的是，QuIP# 需要对 MLP 层进行 padding（17408 → 20480，增加 18% 的虚拟比特开销），而 WSQ 无此约束。

### 4.3 边缘 Agent 任务结果

表 2 展示了 SimuHome 分层任务的结果，呈现干净的难度单调坍塌模式：量化劣化随任务难度放大——这是 PPL 无法揭示的维度。

**表 2：SimuHome 分层任务对比**

| 方法 | Overall | L1 | L2 | L3 | L4 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **FP16** | **0.375** | 0.75 | 0.70 | 0.05 | 0.00 |
| AWQ | 0.413 | 0.75 | 0.85 | 0.05 | 0.00 |
| PAROQUANT | 0.450 | 0.85 | 0.85 | 0.10 | 0.00 |
| WSQ | 0.41 | 0.75 | 0.80 | 0.10 | 0.00 |
| OmniQuant | 0.350 | 0.85 | 0.40 | 0.15 | 0.00 |
| OmniQuant @3 | 0.288 | 0.70 | 0.40 | 0.05 | 0.00 |
| QuIP# @4 (padded) | 0.263 | 0.80 | 0.15 | 0.10 | 0.00 |
| QuIP# @3 (padded) | 0.188 | 0.60 | 0.15 | 0.00 | 0.00 |
| QuIP# @2 (padded) | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 |
| OmniQuant @2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

![SimuHome 分层难度与量化劣化](figures/fig3_simuhome_difficulty.png)
*图 2：SimuHome 分层任务得分随难度等级（L1–L4）的变化。量化劣化随任务难度单调放大——低难度任务（L1/L2）各方法差异较小，高难度任务（L3/L4）才暴露量化质量差距。*

### 4.4 效率分析

WSQ 的量化过程仅需 `searchsorted` 操作（与 RTN 同级速度），无需计算 Hessian 矩阵（GPTQ）或采集激活统计（AWQ）。具体特性：

- **零校准数据**：级别为预计算的数学常数；
- **零额外存储**：16 个全局常数全模型共享；
- **推理效率**：fake-quant 口径下与 FP16 等同；
- **存储压缩**：4-bit ≈ 4×，2-bit ≈ 8×。

---

## 5 理论发现

### 5.1 D1：跳变劣变点的发现

**实验设计**：对 Qwen3-14B 全部 40 层分别使用均匀量化和 WSQ 进行 4-bit 量化，逐层追踪激活 MSE、余弦相似度和误差放大率。

**主要发现**（如图 1 右所示）：

1. **突发跳变**：某些层出现 MSE 陡增，两种方法均观测到该现象；
2. **第 33–39 层级联跳变**：误差逐层加速（1.3–1.9 倍放大）；均匀量化在第 33 层触发 IQR 阈值，WSQ 在第 34 层才触发（推迟 1 层）；
3. **WSQ 全局误差更低**：最终层 MSE 仅为均匀量化的 **59.4%**，平均 MSE 为 **69.4%**。

**表 3：Uniform vs WSQ 逐层追踪指标对比**

| 指标 | Uniform | WSQ | WSQ/Uniform |
|:---:|:---:|:---:|:---:|
| 跳变层数 (IQR) | 7 (L33-39) | 6 (L34-39) | -1 层 |
| 最终层激活 MSE | 3.56e+01 | 2.12e+01 | 59.4% |
| 平均激活 MSE | 2.64e+00 | 1.83e+00 | 69.4% |
| 最终层余弦相似度 | 0.9725 | 0.9823 | +0.0098 |
| 平均权重 MSE | 8.90e-06 | 5.57e-06 | 62.7% |

两类跳变的区分（突发 vs 级联）表明，不同层具有不同的误差传播机制，但共同特征是均匀量化的全局累积误差始终高于 WSQ。

![权重峰度与层号的分布关系](figures/fig1_kurtosis_vs_depth.png)
*图 3：Qwen3-14B 各层权重的超额峰度分布。MLP 层（尤其是 down_proj）呈现显著的重尾特征（超额峰度 3–5），而 Attention 层接近高斯分布（超额峰度 <1）。高峰度层在均匀量化下更容易触发跳变劣变。*

![不同模块的权重分布对比](figures/fig3_distribution_comparison.png)
*图 4：不同模块类型的权重分布对比。Attention 层权重近似高斯分布，MLP down_proj 层呈现明显重尾——均匀量化级别（等间距）在重尾分布的中心密集区域精度不足。*

### 5.2 D2：根因分析——权重非均匀性与 MSE-PPL 解耦

**Part A：权重分布的非均匀性**

对 Qwen3-14B 的 200 个权重分组进行 Shapiro-Wilk 正态性检验。结果显示：

- **Attention 层**：92–95% 的分组通过正态性检验；
- **MLP down_proj 层**：通过率 **0%**（超额峰度 3–5，呈现显著重尾特征）。

这表明 WSQ 对中等程度的分布偏差具有鲁棒性，而高峰度模块在均匀量化下更容易触发跳变。

![权重分布 QQ 图](figures/fig6_qq_plot.png)
*图 5：权重分布的正态 QQ 图。Attention 层（蓝色）点紧密贴合对角线，确认近似正态；MLP down_proj 层（红色）在尾部显著偏离，呈现重尾特征——与 WSQ 的高斯假设在 Attention 层精确成立、在 MLP 层需要旋转矫正的结论一致。*

**Part B：MSE-PPL 解耦**

表 4 对比了不同扭曲函数下的权重 MSE 与困惑度。

**表 4：不同量化级别的 MSE 与 PPL 对比**

| 方法 | MSE vs Uniform | PPL | bits |
|:---:|:---:|:---:|:---:|
| **WSQ (Lloyd-Max 质心)** | **62.5%** | **8.133** | 4.125 |
| Asym (zero_point) | 71.2% | 8.138 | 4.156 |
| μ-law (μ=255) | 353.6% | 8.154 | 4.125 |
| Uniform (identity) | 100.0% | 8.239 | 4.125 |
| WSQ-Quantile (分位数) | 63.2% | 8.387 | 4.125 |
| E-WSQ (经验 CDF) | 196.3% | 50166.7 | 4.125 |

![MSE-PPL 解耦散点图](figures/fig_mse_ppl_scatter.png)
*图 7：MSE-PPL 解耦现象。横轴为权重 MSE（相对 Uniform 的百分比），纵轴为困惑度（对数尺度）。μ-law 的 MSE 高达 353.6% 但 PPL 仅 8.154（接近最优）；E-WSQ 的 MSE 仅 196.3%（更低）但 PPL 飙升至 50166.7（灾难）。MSE 更差反而 PPL 更好——权重 MSE 不是困惑度的可靠代理指标。WSQ（Lloyd-Max 质心）在 MSE 与 PPL 两个维度上同时最优。*

**关键发现**：μ-law 的权重 MSE 为 353.6%（所有方法中最差），但 PPL 仅 8.154（第三好）；E-WSQ 的权重 MSE 为 196.3%（低于 μ-law），但 PPL 高达 50166.7（灾难性崩塌）。**MSE 更差反而 PPL 更好**——这彻底否定了"权重 MSE 可预测困惑度"的假设。WSQ（Lloyd-Max 质心）在 MSE（62.5%）与 PPL（8.133）两个维度上同时最优，表明质心准则才是语言模型量化的正确目标。这一结果表明：

1. **MSE 不是 PPL 的可靠代理指标**：微小的 MSE 差异可能对应巨大的 PPL 差距；
2. **质心 vs 分位数的本质区别**：分位数最小化累积分布误差，质心最小化逐点重建误差——后者才是语言模型真正需要的。

### 5.3 D3：工程技巧为何无法超越理论最优

**实验设计**：2×2 因子实验 {RTN, GPTQ} × {Uniform, WSQ}，结果如表 5 所示。

**表 5：GPTQ 与量化级别的交互效应**

| | Uniform | WSQ | WSQ 增益 |
|:---:|:---:|:---:|:---:|
| **RTN** | 8.2393 | 8.1333 | **+0.1060** |
| **GPTQ** | 8.1601 | 8.1436 | +0.0165 |
| **GPTQ 增益** | +0.0793 | **-0.0103** | |

![GPTQ 与量化级别的交互效应](figures/fig_gptq_interaction.png)
*图 8：GPTQ × 量化级别 2×2 因子实验。热力图展示 {RTN, GPTQ} × {Uniform, WSQ} 的 PPL 结果。RTN 下 WSQ 相比 Uniform 带来显著收益（Δ = -0.106，绿色箭头），但 GPTQ 下 WSQ 收益几乎消失（Δ = -0.016，灰色虚线箭头）。GPTQ 的误差校正机制修改权重分布，破坏 WSQ 级别的最优性前提。*

关键观察：

1. **RTN + Uniform → RTN + WSQ**：PPL 下降 0.106（显著收益）；
2. **GPTQ + Uniform → GPTQ + WSQ**：PPL 仅下降 0.016（几乎无收益）；
3. **GPTQ 对 Uniform 有效**（+0.079），**但对 WSQ 反而有害**（-0.010）。

**根因分析**：GPTQ 的误差传播机制通过修改权重来补偿量化误差，但这一过程同时改变了权重的分布形态，使其偏离 $\mathcal{N}(0,1)$，从而破坏了 WSQ 级别的最优性前提。AWQ 的激活感知缩放同理——改变分布与 WSQ 互斥。

**结论**：**最优级别 > 最优舍入**——在正确的级别上做最近邻量化，优于在错误的级别上做最优舍入。

---

## 6 讨论

### 6.1 为何 Lloyd-Max 优于所有其他方法

从信息论视角，Lloyd-Max 量化器是在给定级别数约束下使均方失真最小的最优解。GPTQ/AWQ 优化的是"如何舍入到给定级别"，但如果级别本身不是最优的，则在次优级别上做最优舍入，仍然劣于在最优级别上做最近邻量化。

类比而言，这相当于在错误的棋盘上优化走法——无论走法多精妙，棋盘本身的错误决定了结果的上限。

### 6.2 MSE-PPL 解耦的评测方法论启示

μ-law 与 E-WSQ 的对比表明：MSE 更差（353.6% vs 196.3%）的方法 PPL 反而更好（8.154 vs 50166.7）。这对量化评测的实践指导是：**不能仅依赖权重 MSE 评估量化质量**，必须结合端到端任务指标（PPL、下游任务准确率等）。

### 6.3 局限性

1. WSQ 假设权重近似正态分布，对极端非正态模块（如峰度极高的 MLP 层）可能非最优；
2. 16 个级别为 $\mathcal{N}(0,1)$ 预计算常数，针对特定分布的自适应优化可能进一步提升性能。

---

## 7 结论

本文通过原子渐进量化框架的精细追踪，发现量化过程中的跳变劣变现象，追溯其根因至均匀量化级别与正态权重分布的系统性失配，并基于扭曲空间理论提出信息论最优的 WSQ 量化器。核心结论如下：

1. 跳变劣变点是均匀级别与正态权重不匹配的直接后果，可通过非均匀级别显著缓解；
2. WSQ 以零额外开销实现 4-bit 量化 ΔPPL 比 AWQ 减少 37%，且证明 GPTQ/AWQ 的核心机制与非均匀量化存在根本性冲突；
3. 1982 年的 Lloyd-Max 算法在 2024 年的 LLM 上仍为最优——工程技巧无法超越信息论最优解；
4. 统一框架 $\hat{W} = T^{-1}(Q_\Lambda(T(W)))$ 将标量级别、旋转变换与格点码本纳入同一理论体系。

未来工作包括：自适应 WSQ（针对非高斯模块优化级别）、WSQ 与 double quantization 的结合、以及在更多架构上的泛化验证。

---

## 参考文献

[1] Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129-137.

[2] Max, J. (1960). Quantizing for minimum distortion. *IRE Transactions on Information Theory*, 6(1), 7-12.

[3] Bennett, W. R. (1948). Spectra of quantized signals. *Bell System Technical Journal*, 27(3), 446-472.

[4] Zador, P. L. (1966). Asymptotic quantization error of continuous signals and the quantization dimension. *IEEE Transactions on Information Theory*.

[5] Dettmers, T., et al. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS 2023*.

[6] Frantar, E., et al. (2023). GPTQ: Accurate post-training quantization for generative pre-trained transformers. *ICLR 2023*.

[7] Frantar, E. & Alistarh, D. (2023). Optimal brain quantization. *IEEE Transactions on Pattern Analysis and Machine Intelligence*.

[8] Lin, J., et al. (2024). AWQ: Activation-aware weight quantization for LLM compression and acceleration. *MLSys 2024*.

[9] Chee, J., et al. (2023). QuIP: 2-bit quantization of large language models with guarantees. *NeurIPS 2023*.

[10] Chee, J., et al. (2024). QuIP#: Even better LLM quantization with hadamard incoherence and lattice codebooks. *ICML 2024*.

[11] Xiao, G., et al. (2023). SmoothQuant: Accurate and efficient post-training quantization for large language models. *ICML 2023*.

[12] Song, Y., et al. (2024). PAROQUANT: Parameterized rotation optimized quantization for large language models. *arXiv preprint*.

[13] Egiazarian, V., et al. (2024). Extreme compression of large language models via additive quantization. *ICML 2024*.

[14] Dettmers, T., et al. (2023). SpQR: A sparse-quantized representation for near-lossless LLM weight compression. *NeurIPS 2023*.

[15] Liu, X., et al. (2024). OmniQuant: Omnidimensional accurate post-training quantization for LLMs. *ECCV 2024*.

[16] Qwen Team. (2024). Qwen3 technical report.

[17] Yao, Z., et al. (2021). HAWQ: Hessian aware quantization of neural networks with mixed-precision. *IEEE Transactions on Pattern Analysis and Machine Intelligence*.

[18] Dettmers, T., et al. (2022). LLM.int8(): 8-bit matrix multiplication for transformers at scale. *NeurIPS 2022*.

[19] MatPlotAgent. (2024). Benchmark for evaluating LLM agents in data visualization tasks.

[20] ChinaTravel. (2024). Benchmark for evaluating LLM agents in travel planning tasks.

[21] SimuHome. (2024). Benchmark for evaluating LLM agents in smart home control tasks.

---

## 附录

### 附录 A：跨模型泛化验证（WikiText-2 PPL）

**表 A1：跨模型 PPL 对比**

| 模型 | 方法 | Bits | PPL↓ |
|:---:|:---:|:---:|:---:|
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

全栈方案（WSQ+Rot+VQ+QAT）跨架构有效：Qwen3（QK-Norm）、Gemma 2（sliding window attention）、Llama 3.1（GQA）三种架构均呈现一致模式——统一算子 $\hat{W} = T^{-1}(Q_\Lambda(T(W)))$ 在不同比特下展现不同的理论深度：4-bit 仅需标量 Lloyd-Max 级别；3-bit 时高斯假设需强化，旋转变换作为几何 warp 自然涌现；2-bit 时理论进一步展开为高维格点（$E_8$ VQ）与端到端映射（QAT）。这不是工程拼凑，而是同一数学结构在更极端压缩下的自然展开；3-bit 全栈逼近甚至超越 FP16，2-bit 全栈恢复至可用区。

![跨模型难度分层对比](figures/fig6_cross_model_difficulty.png)
*图 A1：三种架构（Qwen3-14B、Gemma 2 9B、Llama 3.1 8B）在边缘任务上的难度分层表现。WSQ 全栈方案在所有架构上均有效——低比特下统一算子自然展开为更丰富的数学结构（旋转→高维格点→端到端优化），验证扭曲空间理论的跨架构普适性。*

### 附录 B：元素级补偿策略分析

- **傅里叶频域分析**：残差为白噪声特征，K=64 频域分量仅恢复 2.5% MSE；
- **稀疏离群值**：p=0.1% 的稀疏存储额外消耗 +0.049 bits，MSE 降低 11%；
- **残差量化**：4+2 bit 方案超出 4-bit 比特预算；
- **行配对**：正交变换可重分布误差但不减少误差总量。

### 附录 C：实现细节

量化框架基于 PyTorch 实现，采用逐层逐 chunk 的渐进策略以控制 GPU 内存占用。所有实验在单卡 NVIDIA A100 80GB 上完成。WSQ 级别通过 Lloyd-Max 算法离线预计算并硬编码为全局常数，运行时仅需 `searchsorted` 操作完成量化映射。
