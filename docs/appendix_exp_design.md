# 附录补充实验设计（审稿点4 & 点5）

日期: 2026-07-28 · 执行节点: n1 (4×A100 40G) · 模型: Qwen3-14B

## E-P5: LoRA 补偿器放置消融（诊断→修复因果链闭合）

**支撑论文声明**: "compensators are deployed specifically on diagnosis-identified
jump layers"——证明诊断模块不是装饰性的。

### 设计
- 量化配置: WSQ 2-bit + Hadamard rot + VQ(d=8), group=128, seed=0（论文 @2 主配置）
- Step 1 诊断: 校准数据 = WikiText-2 **train** 前 8×1024 tokens（避免测试集泄漏）。
  逐层相对激活误差 e(l) = ||h_q(l) − h_fp(l)|| / ||h_fp(l)||，
  Tukey IQR 规则（Q3 + 1.5×IQR，与论文 §3.1 一致）→ 跳变层集合 J。
- Step 2 三臂训练（除 LoRA 可训层外完全一致）:
  | 臂 | LoRA 可训练层 | 期望 |
  |---|---|---|
  | jump | J（诊断集合） | ≈ all，且 ≪ random |
  | random | 从补集均匀抽 |J| 层, seed=42 | 显著差于 jump |
  | all | 全部 40 层 | 上界参考 |
  静态基线 = 诊断步的 pre-QAT PPL（LoRA=0）。
- 训练预算（三臂严格相同）: general 阶段, WikiText-2 train 2000 样本,
  1 epoch, seq 1024, batch 1 × grad-accum 8, lr 2e-5, LoRA r=16 α=32,
  paged_adamw_8bit, grad-ckpt, HF Trainer 默认 seed=42（数据顺序一致）。
- 指标: WikiText-2 test 滑窗 PPL（window 2048, stride 512, 与论文统一协议）
  + 各臂可训练参数量。

### 设计自审
1. 预算公平: 三臂数据/步数/lr/seed 全同，唯一变量是哪些层的 LoRA 可动。✔
2. 零初始化保证: lora_B=0 → 冻结层增量恒为 0，不引入噪声。✔
3. 无泄漏: 诊断用 train 切片，评测用 test。✔
4. 可证伪: 若 random ≈ jump，则诊断定位无效——如实报告并回改论文表述。✔
5. VQ k-means seed=0 固定 → 三臂量化基座逐位一致。✔
6. 若 IQR 集合为空则如实报告（依据既有 2-bit 检测结果，预期 |J|≈7）。✔
7. PPL 在 fake-quant+LoRA 模型上就地评测（三臂协议一致；merge+requant
   对三臂影响相同，不影响相对结论），附录中如实注明。✔

## E-P4: 难度-损伤放大曲线（"不成比例放大"量化证据）

**支撑论文声明**: "task difficulty disproportionately amplifies quantization
damage"。

### 设计
- 数据源: n1 上既有分层评测的**逐样本**结果（SimuHome L1–L4, 每层 20 样本,
  metadata.difficulty 标注; temperature=0 确定性解码）。
  方法覆盖: FP16 / OmniQuant@4/3/2 / QuIP#@4/3/2 / AWQ@4 / WSQ 系列。
- 统计量: 每难度层 L 的相对损伤 D_m(L) = 1 − score_m(L) / score_fp16(L)
  （score_fp16(L)=0 的层如实标记不可计算）。
- 置信区间: 对每层 20 个样本做 10,000 次 bootstrap 重采样 → 95% CI。
- 判据: D_m(L) 随 L 单调不减且增幅超线性（相邻层差 ΔD 递增）即支持
  "disproportionately"；只呈现观察到的模式，不外推。

### 设计自审
1. 不新增基准、不改评分器，只做既有逐样本数据的严格统计聚合。✔
2. bootstrap 是 20 样本/层下最稳妥的 CI 方法（无分布假设）。✔
3. 若某方法某难度层数据缺失，宁可缺格也不插值。✔
4. temperature=0 → 单次运行即总体（无采样方差），CI 反映样本间方差。✔

## 产出
- `results/exp_lora_placement/{diagnosis,arm_jump,arm_random,arm_all}.json`
- `results/exp_difficulty_curve/difficulty_damage.json` + Markdown 表
- 附录新增两节: LoRA Placement Ablation / Difficulty–Damage Analysis
