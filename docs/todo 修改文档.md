# TODO 修改文档（AAAI 拒稿后修订）

> 依据 AAAI 评审意见整理。目标：补充实验后重新投递。

---

## 核心主线（后续所有修改必须紧扣此线）

**针对传统量化以固定校准集一次性压缩、无法感知不同输入样本引发的动态量化跳变（样本级误差突增）的问题，本文提出 Q-Agent——一个诊断驱动的量化自适应闭环系统：运行时监测样本级量化劣变，通过跳变神经元诊断定位损伤来源，由可学习触发策略决定何时启动局部适配，适配后重量化回纯 N-bit 实现零额外部署开销，使量化模型在边缘端随使用持续自我改进（deploy→observe→trigger→adapt→redeploy），在 SimuHome 等边缘 Agent 任务上将 2-bit 模型从接近崩溃恢复至接近 FP16 水平。**

---

## 一、逻辑矛盾类

### 1. [严重] 神经元级混合精度 vs 纯 N-bit 零开销部署 自相矛盾
- Section 3 核心创新：定位 Jump Neurons 并 protect_neurons（提升至 4-bit），Table 5 展示 Effective bits = 2.25 bit/layer。
- Section 4 + 摘要：声称 "true N-bit deployment with zero storage growth"，LoRA 吸收回基础权重后重新量化为纯 2-bit。
- 矛盾：若最终重量化回纯 2-bit，Section 3 保护的 4-bit 局部混合精度去哪了？若保留了 4-bit（2.25-bit），则不是 "True 2-bit"，Table 2 的 "Q-agent @2 (bits=2)" 是概念虚标。
- 待办：讲清诊断出的混合精度掩码在多轮 Re-quantization 中如何保留或妥协。

### 2. Edge LLMs 定位 vs 14B 端侧 QAT 反向传播 工程逻辑脱节
- 题目/摘要定位 Edge LLMs；用 Trigger MLP <1K 参数量论证端侧可行。
- 但 adaptation 需对 14B 模型做 QAT（Fake-Quant + STE 梯度反向传播），端侧执行 1500 episodes。
- 端侧设备显存/算力难以承受 14B 全精度单次推理，更不用说反向传播的激活显存。
- 待办：重新定位应用场景或论证 adaptation 的实际执行环境（端侧 vs 云端）。

### 3. Reward 信号逻辑黑盒
- 声称 Trigger "requires no manually labeled data, only the score delta observed after triggering as a reward signal (R_t = Δscore_t − c_trigger)"。
- 端侧真实部署中用户输入无 Ground Truth，Δscore（任务成功率增量）从何而来？
  - 若依赖人工或外部环境仿真器 → 推翻"无需人工标注、自主进化"论点；
  - 若为无监督伪标签 → 正文从未说明。
- 待办：明确 reward 信号的真实来源与获取机制。

### 4. Edge Task 评估 vs 通用 Benchmark 论述矛盾
- 贡献三强力论证 PPL/MMLU "substantially underestimate" 量化损伤，呼吁 edge Agent benchmark。
- 但 Table 2 依然报告 PPL、MMLU、MNLI、QNLI、adv_glue、TruthfulQA 六项通用指标，且用大量篇幅讨论 "near-lossless 4-bit compression"、"3-bit methods diverge" 等通用 benchmark 结论。
- 待办：明确定位 Table 2 作用（如"参考基线证明 Q-agent 在传统指标上不退步"），删减通用 benchmark 深度讨论。

### 5. [M3] 动态诊断可实现性 vs 最终静态权重 逻辑断点
- 论文用输入相关的 pre-/post-quant activation error 诊断神经元，每次只保护"当前输入"对应的异常神经元；但最终部署物是固定的重量化权重。
- 未说明：逐输入结果如何在时间窗口内聚合为持久 mask；部署端如何获得 FP16 参考激活。
- 式(1) 中 Wbase 定义不清：原始 FP16 权重 / 量化权重反量化值 / 额外影子副本？
  - 若需保留 FP16 shadow model → 存储主张不成立；
  - 若从量化权重反量化合并 → 累计误差机制不同；
  - 若每个输入切换精度配置 → 推理实现和开销完全不同。
- 待办：给出严格时间尺度与伪代码：诊断发生时机（初始压缩/触发适配/每个请求）、参考激活来源、mask 聚合/淘汰规则、Wbase 表示、多轮重量化状态。

### 6. [M1] 三组件未形成端到端验证的完整系统
- Figure 2 将诊断、触发、适配、重量化描述为闭环，但实验分别验证：静态 Q-Agent 结果、独立诊断循环、触发策略模拟、两种部署路径。
- 缺少：同一模型同一数据流完整执行"部署→诊断→触发→适配→重量化→再部署"的轨迹；逐组件消融。
- 影响：只能说明各部件分别可能有效，不能支持"Q-Agent 完整闭环导致持续自我改进"的中心主张。
- 待办：用统一协议报告完整闭环；或收窄贡献为"系统设计与分组件初步验证"。

## 二、数据一致性矛盾类

### 1. [严重] FP16 基线数据前后不一致：0.44 还是 0.375？
- Table 1（p.6）：FP16 SimuHome 综合得分 SH-Ov = 0.44。
- p.6 正文 + p.7 Conclusion："Measured against the FP16 baseline (0.375)… lifts the SimuHome score from 0.375 to 0.44 (+17% over FP16)"。
- 待办：核对 FP16 真实数值，统一 Table 1 与正文；若 0.44 为 FP16 真实值，则 "+17% over FP16" 不成立，需修正表述。

### 2. [严重] 2-bit PPL 数据相差数个数量级：8.97 vs 676,159 vs 328万 vs 599万
- Table 2：Q-agent @2 WikiText-2 PPL = 8.970。
- Table 3：诊断-修复循环从 5,992,334 经 3 轮收敛到 3,286,640。
- 正文 p.5："pure WSQ @2 collapses to 676,159"。
- 正文 p.6："Starting from Qwen3-14B's 2-bit WSQ quantization (initial PPL ~6 million)"。
- 待办：区隔"仅结构修复阶段 PPL" vs "加入 LoRA 恢复后 PPL"，标注每个 PPL 数字对应的阶段与配置，消除量级矛盾。

### 3. [严重] 摘要 "0.15" 来源不明
- Abstract："the 2-bit model improves from a static SimuHome score of 0.15 to 0.44 over 1500 episodes"。
- Table 1：静态 Q-agent @2 SH-Ov = 0.24；OmniQuant/QuIP# @2 = 0.00；全文无任何 baseline/初始状态为 0.15（仅 QuIP# @4 在 L2 单项为 0.15）。
- 待办：核实 0.15 来源（笔误或未报告实验），统一摘要与 Table 1。

### 4. [严重] 结论 "676,159" vs Table 3 "5,992,334"
- Conclusion："Q-agent reduces 2-bit PPL from 676,159 to 8.97"。
- 正文 p.5："pure WSQ @2 collapses to 676,159"（WikiText-2 PPL）。
- Table 3 诊断闭环起始 PPL = 5,992,334，同样描述为 "Qwen3-14B's 2-bit WSQ quantization"。
- 同一模型、同一方法出现两个相差 9 倍的数字；若数据集/配置不同未标注。
- 待办：核对两个数字的真实评估设置并标注差异。

### 5. Table 1 与 Figure 6 在线适配衔接缺失
- Table 1 报告静态性能（单次量化+QAT 后直接评估），Figure 6 展示 1500 episodes 在线适配。
- 未说明 Table 1 的 Q-agent 数字对应适配过程的哪个节点（episode 0？中间状态？）。
- 待办：明确标注 Table 1 的评估时间点，并在 Figure 6 上标注对应位置。

## 三、实验严谨性问题类

### 1. Table 3 Round 2 PPL 反升 9.3% 被轻描淡写
- Round 1 PPL 4,036,474 → Round 2 4,410,105（+9.3%），文中仅称 "slightly raises PPL"。
- 可能原因：bump_bits 修复策略清除 protect_mask，导致已保护神经元退回 2-bit，存在副作用风险。
- 待办：正视 9.3% 回升，深入分析 bump_bits 的副作用机制。

### 2. Table 3 神经元异常数量跳变未解释
- Round 1：5 个 jump layers，611 个 neuron jumps。
- Round 2：2 个 jump layers，8,527 个 neuron jumps（单层均值 ~4,264）。
- Round 3：1 个 jump layer，8,317 个 neuron jumps（单层 8,317）。
- Qwen3-14B hidden_dim ≈ 5120，单层 8,317 个"异常神经元"可能超过实际维度。
- 待办：说明 "neuron jumps" 计量单位（是否跨 group/head 计数），解释 14 倍跳变与单层数量超维度问题。

### 3. "5×" 性能差异声明缺乏直接数据支撑
- 贡献三声称 "methods with similar PPL diverge by more than 5× on high-difficulty tasks"。
- Table 1 实际：SH-L3 上 AWQ=0.05 vs Q-agent=0.20（4×，非 5×）；SH-L4 上所有方法 0.00-0.05，比值无意义。
- 待办：找到支撑 5× 的确切数据，或修正为 4× 等有据数字。

### 4. [M8] 方法与复现信息不足，实际 Q-Agent 配方不清
- 模型型号不全：Gemma 2 尺寸及各实验对应具体型号未系统列明；正文称评估三个架构，实质主要是 Qwen3，Figure 5 仅补 Llama，Gemma 未报告。
- 超参数缺失：LoRA rank/作用层、学习率、步数、batch、优化器、每阶段数据量、随机种子、量化 scale/zero-point 方案、触发超参数。
- 技术成分不清：结果解释突然引入 WSQ、rotation preprocessing、vector codebook，未说明 Q-Agent 是否组合这些技术。
- 待办：给出完整算法、超参数表、可用性声明；逐项列明每个 baseline 与 Q-Agent 的基础量化器、预处理、训练数据和预算，并补充对应消融。

## 四、审稿人要求的具体行动

- **M1（闭环验证）**：用统一协议报告完整闭环——每次触发前后、适配前后、重量化前后的性能、有效位宽、耗时和资源变化；增加消融：去掉诊断、固定触发、不重量化、普通 LoRA/QAT。若无法补充，把贡献收窄为系统设计与分组件初步验证。
- **M3（诊断形式化）**：给出严格时间尺度与伪代码；明确参考激活来源、mask 聚合/淘汰规则、Wbase 表示、多轮重量化状态。
- **M8（可复现性）**：给出完整算法、超参数表和可用性声明；逐项列明 baseline 与 Q-Agent 的基础量化器、预处理、训练数据和预算，补充对应消融。

## 五、补充实验计划

（待补充）

## 六、实验环境

- **SSH 主机**：`quant_agent`
- **远程项目路径**：`/home/wangsf/maosw/quant_agent/`
- **GPU**：2 × NVIDIA A100-SXM4-40GB
- **Conda 环境**：`quant_agent`（激活命令：`conda activate quant_agent`）
- **模型路径**：`/home/wangsf/maosw/used/model/` 下
- **代码同步**：远程无法访问 GitHub，本地修改后通过 `scp` 直传对应文件到远程路径
