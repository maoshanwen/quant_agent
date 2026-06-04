# 任务自适应量化 Agent — 架构设计（草案）

| 字段 | 内容 |
|------|------|
| 版本 | v0.4 Draft |
| 关联 | [quant_agent_todo.md](quant_agent_todo.md) |

---

## 1. 核心设计原则（已确认）

> **LLM 增强感知与建议，确定性系统保留裁决——智能往上长，可信边界不松。**

### 1.1 含义

| 层级 | 职责 | 特性 |
|------|------|------|
| **LLM 增强层**（可选，离线） | 任务语义理解、calib 策展、Planner **候选**、失败归因说明、报告生成 | 非裁决、可关闭、建议须落日志 |
| **确定性决策层**（必选） | 规则/优化 Planner、16GB 预算、Evaluator、**SafetyGovernor**、publish/rollback | 可复现、可审计、同输入同输出 |
| **工具层**（无状态） | GPTQ/AWQ、评测、Mac/NVIDIA bench | 被上层调用 |

**禁止**：LLM 直接输出最终 `QuantPlan` 并发布，或绕过 floor 闸门。

### 1.2 与「普通编排工具」的区别

编排器：固定 DAG、无记忆、开环。  
本 Agent：有 WorldModel/Registry、按任务簇闭环迭代、与 **上一版 stable** 对比后才可上线。

智能体现在：**是否迭代、迭代谁、如何分配预算、能否发布、失败如何局部修复**——不依赖 LLM 亦可实现；LLM 用于提升「感知与建议」质量。

---

## 2. 总体架构

```mermaid
flowchart TB
  subgraph online [Online_Runtime]
    Req[Request] --> Router[TaskRouter]
    Router --> Profile[ProfileSelector]
    Profile --> Exec[InferenceEngine]
    Exec --> Trace[TraceCollector]
  end

  subgraph agent [QuantAgent]
    Trace --> World[WorldModel]
    World --> Trigger[IterationTrigger]
    Trigger --> Perceive[Perceive]
    Perceive --> PlanDet[DeterministicPlanner]
    Perceive -.-> LLMHint[LLMAdvisor_optional]
    LLMHint -.-> PlanDet
    PlanDet --> Act[ToolExecutor]
    Act --> Gov[SafetyGovernor]
    Gov --> Reg[ArtifactRegistry]
  end

  subgraph tools [Tools]
    Act --> Quant[QuantBackends]
    Act --> Eval[Evaluator]
    Act --> Bench[HardwareBench]
  end

  Reg --> Profile
  Reg --> Router
```

虚线：LLM 仅提供 **hints/candidates**，不直连 Governor。

---

## 3. LLM 接入矩阵（分期）

| 能力 | 阶段 | LLM 角色 | 裁决方 |
|------|------|----------|--------|
| 任务路由辅助 | M2+ | 语义分类建议 | TaskRouter（规则/embed 为主） |
| 校准集策展 | M2+ | 难例/多样性筛选建议 | CalibCurator（确定性采样兜底） |
| Planner 候选 | M3+ | 生成 2–3 套候选方案 | DeterministicPlanner 选优 |
| 失败归因说明 | M2+ | 自然语言根因 | 局部回退策略由规则执行 |
| 评审报告 | M2+ | 叙述 v{n} vs v{n-1} | 指标数字来自 Evaluator |
| publish / rollback | 全程 | **不使用** | SafetyGovernor |
| floor / 16GB 检查 | 全程 | **不使用** | 硬编码闸门 |

### 3.1 部署约束

- LLM 调用仅在 **离线环**，不进在线推理热路径。
- 默认支持 **本地小模型** 或脱敏后调用；trace 默认存 prompt 哈希而非明文。
- 所有 LLM 输出写入 `decision_log`，标注 `source: llm_advisor` 与模型版本。

---

## 4. 核心模块（确定性为主）

| 模块 | 职责 |
|------|------|
| TaskRouter | `cluster_id` + `profile_id` |
| WorldModel | 每簇流量、stable 版本、Pareto、漂移 |
| IterationTrigger | 何时启动 adapt |
| Profiler | 敏感度、KV 统计 |
| CalibCurator | 簇 calib 池（≥30% 通用） |
| DeterministicPlanner | 16GB 内 bit/KV/profile 分配 |
| QuantEngine / Evaluator / HardwareBench | 工具 |
| SafetyGovernor | 唯一 publish/rollback 权威 |
| ArtifactRegistry | 版本、指标、决策链 |


---

## 5. 发布裁决流（确定性）

```text
候选方案（可含 LLM 建议）
  → 16GB 预算检查（Mac + NVIDIA 若双平台）
  → floor 评估 + 簇 holdout
  → 相对 v{n-1}: ①更快 OR ②更准
  → Governor: publish_canary | reject | relax_layers_retry
  → canary 5% 监控 → stable | rollback
```

---

## 6. 状态机（FSM）

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> Collecting: trigger
  Collecting --> Planning: calib_ready
  Planning --> Quantizing: plan_ok
  Quantizing --> Evaluating: artifact_built
  Evaluating --> BenchMarking: floor_pass
  BenchMarking --> Canary: gain_ok
  BenchMarking --> Attributing: gain_fail
  Attributing --> Planning: relax_retry
  Canary --> Stable: ok
  Canary --> RollingBack: fail
  RollingBack --> Idle
  Stable --> Idle
```

---

## 7. MVP 与演进

| 里程碑 | 智能形态 |
|--------|----------|
| M1 | 纯确定性：规则 Planner + Governor + Registry |
| M2 | + calib 策展规则；可选 LLM 报告/归因 |
| M3 | + LLM Planner 候选；在线 profile/灰度 |
| M4 | + bandit/Pareto；多模态 targets |

---

## 8. 量化工具与方法

### 8.1 分析方法

| 能力 | 用途 |
|------|------|
| 激活统计（min/max、百分位） | 发现 outlier 层，辅助定 scale |
| Hessian / Fisher 近似 | 权重敏感度，支撑 GPTQ 类后端 |
| 层级贡献度（ablation、梯度范数） | 任务相关层优先级，输入 Planner |
| KV 长度与命中率分析 | 指导 KV 比特宽与 cache 策略 |
| 误差传播 / 端到端敏感度 | 混合精度分配 |

### 8.2 量化方法（后端适配，非自研）

| 类型 | 方法 |
|------|------|
| 权重量化 | GPTQ、AWQ、RTN、SmoothQuant |
| 激活 | W8A8、W4A16、动态 per-token scale |
| KV | INT8/INT4、per-head scale、窗口化 cache |
| 混合 | 敏感层 FP16/INT8，其余 INT4 |

### 8.3 量化对象

| 对象 | MVP | 说明 |
|------|-----|------|
| Linear（Q/K/V/O、MLP） | 是 | 主压缩对象 |
| KV cache | 是 | 按层/按 head 差异化 |
| Embedding / LM head | 是 | 默认较高精度或跳过 |
| Conv2d / CrossAttention | 否（预留） | 多模态扩展 |

### 8.4 评估方法

| 类型 | 内容 |
|------|------|
| Floor | PPL（WikiText/C4 子集）、MMLU-lite、指令跟随抽检 |
| 任务专用 | 代码、摘要、对话等按簇配置 |
| 效率 | 体积、峰值内存、prefill/decode tokens/s |

**默认闸门阈值（可配置）**

| 闸门 | 默认阈值 |
|------|----------|
| PPL 劣化 | ≤ 5% vs FP16 baseline |
| MMLU-lite | 绝对下降 ≤ 2pt |
| 任务专项 | 下降 ≤ 1% |

### 8.5 校准集

| 类型 | 说明 |
|------|------|
| 静态池 | WikiText、Pile 子集、ShareGPT 抽样等，冷启动 |
| 动态池 | 从 trace 按簇采样，脱敏、去重、长度分层 |
| 混合策略 | 每簇至少 30% 通用样本，降低过拟合风险 |
| 版本化 | `calib_id` 与每次量化绑定，支持复现 |
| 量化引导进化 | 参考 QRPE，用量化损失反馈筛选/进化校准数据 |

#### 8.5.1 QRPE 校准数据进化策略（待集成）

> 参考论文：QRPE: Taming Quantization Errors via Quantization-guided Relative Prompt Evolution (ACL 2025 submission)
>
> 核心发现：校准数据的质量对量化精度的影响大于量化方法本身的选择。QRPE 在 Qwen3-8B INT4 上将精度损失从 2.69% 降至 1.50%（降幅 44%），且不修改任何模型参数。

**与本 Agent 的关系**

QRPE 解决的是"同一个模型怎么量化得更好"（天花板 = FP16），本 Agent 解决的是"模型在任务上越来越强且越来越小"（天花板不断提升）。两者互补：QRPE 的校准进化策略可增强本 Agent 的 `CalibCurator` 模块，使每轮迭代的量化步骤本身也更优。

**QRPE 四步循环（可集成到 CalibCurator）**

```text
1. Homologous Rollout — 用同族模型集合生成多组候选校准文本
2. Quantization-guided Reward — 对每组候选做"试量化"，用量化重建损失当 reward
3. Semantic Advantage Extraction — 对比 best vs worst，LLM 反思"为什么这组校准数据更好"
4. Experience Library Evolution — 将反思结论更新到经验库，下轮生成更优校准数据
```

**集成要点**

| 要点 | 说明 |
|------|------|
| 位置 | `CalibCurator.prepare()` 内部，在加载原始校准数据后增加进化步骤 |
| 奖励信号 | 用 GPTQ 的 Hessian 重建损失（HW-MSE），量化一次即可获得 |
| 生成器 | 用目标模型自身 (self-homologous) 或同族更大模型 |
| 开销 | 每轮进化需 K 次试量化（K = 候选数，通常 3-5），可接受 |
| 与微调的配合 | 先 QLoRA 微调 → 再用 QRPE 进化校准数据 → 再量化，两步收益叠加 |

#### 8.5.2 最小 Token 覆盖集 × 差异化 Embedding 量化（边缘场景优化）

> 核心观察：边缘任务只使用词表中很小一部分 token。一个 128K 词表的 8B 模型，Embedding + LM head 占约 2GB（FP16），但家电控制场景实际涉及的 token 可能只有几千个。对于任务不涉及的 token，其 embedding 向量可以被激进量化甚至剪枝，因为推理时这些 token 几乎不会被激活。

**思路：从 token 级别做差异化量化**

```text
全量词表: 128,256 tokens
  Embedding 层: 128,256 × 4,096 × 2 bytes ≈ 1.0 GB (FP16)
  LM head 层:   128,256 × 4,096 × 2 bytes ≈ 1.0 GB (FP16)
  合计 ≈ 2.0 GB，占 8B 模型 FP16 体积的 ~12%

    │
    ▼  统计任务数据中实际出现的 token
    │
任务 token 覆盖集 T_task (比如 3000 个 token)
  "打开" "关闭" "空调" "温度" "度" "客厅" "卧室"
  数字 0-9, 标点, 常用连接词, tool_call 格式符号...

    │
    ▼  差异化精度分配
    │
  ┌─ T_task 内的 embedding (3K tokens):  保 FP16 / INT8
  │    这些 token 的表示精度直接决定任务准确率
  │
  └─ T_task 外的 embedding (125K tokens): 激进量化 INT2 / 剪枝
       这些 token 在任务中几乎不被激活
       极端情况: 直接裁剪词表，只保留 T_task

结果:
  Embedding: 3K × 4096 × 2 + 125K × 4096 × 0.25 ≈ 0.15 GB (原 1.0 GB → 节省 85%)
  LM head:   同理
  合计节省 ≈ 1.7 GB
```

**最小 Token 覆盖集的构建**

```python
def build_token_cover(task_data, tokenizer, coverage=0.999):
    """从任务数据中提取最小 token 覆盖集.

    Args:
        task_data: 所有任务文本 (训练+评测)
        tokenizer: 模型的 tokenizer
        coverage: 覆盖率阈值 (0.999 = 覆盖 99.9% 的 token 出现)

    Returns:
        essential_ids: 必须保留高精度的 token id 集合
    """
    from collections import Counter
    token_freq = Counter()
    for sample in task_data:
        ids = tokenizer.encode(sample["text"])
        token_freq.update(ids)

    # 按频率降序排列
    sorted_tokens = sorted(token_freq.items(), key=lambda x: -x[1])
    total = sum(token_freq.values())

    # 贪心选取直到覆盖 99.9%
    cumulative = 0
    essential_ids = set()
    for token_id, freq in sorted_tokens:
        essential_ids.add(token_id)
        cumulative += freq
        if cumulative / total >= coverage:
            break

    # 加入结构性必须 token (BOS, EOS, pad, tool_call 标记等)
    for special in tokenizer.all_special_ids:
        essential_ids.add(special)

    return essential_ids
```

**差异化量化的实现方式**

| 方式 | 做法 | 节省 | 风险 |
|------|------|------|------|
| **分级量化** | T_task 内 INT8，T_task 外 INT2 | ~70% embedding 体积 | 最安全，罕见 token 仍可用但精度低 |
| **词表裁剪** | 直接删除 T_task 外的 token，重建 embedding 矩阵 | ~95% embedding 体积 | 模型无法处理任何 OOV token |
| **低秩近似** | T_task 外的 embedding 用 SVD 压缩到 rank-16 | ~80% embedding 体积 | 折中方案，保留语义近似 |
| **聚类共享** | T_task 外的 token 按语义聚类，每簇共享一个 embedding | ~85% embedding 体积 | 簇内 token 不可区分 |

**推荐方案：分级量化（最安全）**

```text
Layer              │ T_task token      │ 其余 token
───────────────────┼───────────────────┼──────────────────
Embedding          │ FP16 / INT8       │ INT2 / INT4
Transformer layers │ 按 sensitivity 混合精度 (现有 Planner 逻辑)
LM head            │ FP16 / INT8       │ INT2 / INT4
```

**扩展到中间层：激活路径感知量化**

最小 token 覆盖集的思路可以从 embedding 层扩展到中间层：

1. 在覆盖集数据上做前向传播，记录每层每个神经元的激活频率
2. 高频激活的神经元（任务热路径）保高精度
3. 低频/零激活的神经元（任务冷路径）激进量化

```text
任务数据前向 → 采集每层激活统计
    │
    ├─ 热路径 (激活频率 > p99): INT8
    ├─ 温路径 (激活频率 p50-p99): INT4
    └─ 冷路径 (激活频率 < p50): INT2 / 剪枝
```

这与现有 `sensitivity.py` 的分析可以结合：sensitivity 分析告诉你"哪层重要"，激活路径分析告诉你"那层里哪些神经元对任务重要"。

**与现有模块的关系**

| 模块 | 变更 |
|------|------|
| `CalibCurator` | 新增 `build_token_cover()` 方法，输出 `essential_token_ids` |
| `ModelArchConfig` | 新增 `task_vocab_size` 字段，记录任务实际词表大小 |
| `LayerQuantSpec` | `EmbeddingQuantSpec` 新增 `essential_token_ids` + `non_essential_bits` 字段 |
| `memory_calc` | `compute_weight_memory()` 中 embedding 体积按分级精度计算 |
| `DeterministicPlanner` | 在分配精度前先做 token 覆盖分析，embedding 层单独处理 |
| `sensitivity` | 新增 `analyze_activation_path()` 用覆盖集数据分析中间层热/冷路径 |

**预期收益（8B 模型 + 家电场景）**

| 组件 | FP16 | 全 INT4 | Token 覆盖集分级量化 |
|------|------|---------|-------------------|
| Embedding | 1.0 GB | 0.25 GB | **~0.15 GB**（3K token FP16 + 125K token INT2） |
| LM head | 1.0 GB | 0.25 GB | **~0.15 GB** |
| Transformer 层 | 14.0 GB | 3.5 GB | 3.5 GB（不变，由 Planner 决定） |
| **合计** | **16.0 GB** | **4.0 GB** | **~3.8 GB** |

单看 embedding/LM head 的节省不算巨大（~0.2 GB），但这个思路的真正价值在于**扩展到中间层的激活路径感知量化**——如果任务只激活 30% 的神经元，理论上 70% 的参数可以量化到 INT2，这才是大头。

### 8.6 硬件与推理栈

| 层级 | 策略 |
|------|------|
| Cost model | 粗筛比特宽组合 |
| llama.cpp / ONNX Runtime | 实测确认延迟与 KV 行为 |

---

## 9. Profiler 指标体系（参考 kvsim_cli）

> 设计原则：模型架构作为结构化数据输入 → 纯函数推导派生指标 → 确定性决策。
> 峰值内存为**可配置参数**（`peak_memory_gb`），非硬编码。

### 9.1 模型架构输入参数（结构化预设）

参考 `kvsim_cli/kvsim/models.py` + `kv_calc.py` 的 TypedDict 模式。

| 参数 | 说明 | 来源 | 复用情况 |
|------|------|------|----------|
| `num_layers` | 总层数 | HF config | ✅ 复用 kvsim 模式 |
| `hidden_size` | 隐藏维度 | HF config | ✅ 复用 kvsim 模式 |
| `num_heads` / `num_kv_heads` | 注意力头数 / KV 头数 | HF config | ✅ 复用 kvsim 模式 |
| `head_dim` | 每头维度 | HF config | ✅ 复用 kvsim 模式 |
| `intermediate_size` | MLP 中间维度 | HF config | ✅ 复用 kvsim 模式 |
| `vocab_size` | 词表大小 | HF config | ✅ 复用 kvsim 模式 |
| `kv_lora_rank` / `qk_rope_dim` | MLA 架构参数 | HF config（如有） | ✅ 复用 kvsim kv_calc |
| `n_routed` / `experts_per_tok` / `moe_intermediate` | MoE 参数 | HF config（如有） | ✅ 复用 kvsim kv_calc |
| `layer_types[]` | 每层类型标注（dense/MoE/linear_attn） | 🆕 需解析 | 🆕 新建 |

### 9.2 硬件约束参数

参考 `kvsim_cli/kvsim/gpus.py` 的 TypedDict 模式。

| 参数 | 说明 | 默认值 | 复用情况 |
|------|------|--------|----------|
| `peak_memory_gb` | **峰值内存预算**（总闸） | 可配置 | 🔄 改造 kvsim `hbm_gb` |
| `hbm_bw` (TB/s) | HBM 带宽 | 按设备 | ✅ 复用 kvsim GpuPreset |
| `compute_flops` (PFLOPS) | 算力上限 | 按设备 | ✅ 复用 kvsim fp8/fp4 |
| `target_platform` | 目标平台 (mac_metal / nvidia_cuda) | 必填 | 🆕 新建 |
| `max_batch_size` | 目标最大并发 | 可选 | 🆕 新建 |
| `target_seq_len` | 目标序列长度 | 可选 | 🆕 新建 |

### 9.3 内存占用指标（Profiler 输出）

#### 9.3.1 权重内存

| 指标 | 公式 | 复用情况 |
|------|------|----------|
| `weight_bytes_per_layer[i]` | `params_i × bytes_per_param(bit_width_i)` | 🆕 新建 |
| `weight_total_gb` | `Σ weight_bytes_per_layer / 1e9` | 🆕 新建 |
| `weight_gb_at_bits(b)` | 整体以 b-bit 量化时的权重体积 | 🆕 新建 |

#### 9.3.2 KV Cache 内存

| 指标 | 公式 | 复用情况 |
|------|------|----------|
| `H` (KB/token) | 每 token KV 大小，按注意力架构算 | ✅ **直接复用** kvsim `compute_kv()` |
| `H_quantized` (KB/token) | 量化后 KV 大小 `H × (kv_bits / 16)` | 🔄 在 kvsim 基础上加缩放 |
| `kv_memory_gb(seq, bs)` | `bs × seq × H_quantized / 1e6` | 🔄 改造 kvsim decode bs 公式 |
| `linear_state_bytes` | MLA/Hybrid 固定状态 | ✅ **直接复用** kvsim |

#### 9.3.3 Activation 内存

| 指标 | 公式 | 复用情况 |
|------|------|----------|
| `activation_per_layer_gb` | `bs × seq × hidden × 2 × n_tensors / 1e9` | 🆕 新建 |
| `peak_activation_gb` | 取决于是否 gradient checkpointing | 🆕 新建 |

#### 9.3.4 总内存预算检查

| 指标 | 公式 | 复用情况 |
|------|------|----------|
| `total_memory_gb` | `weight + kv_cache + activation + overhead` | 🆕 新建 |
| `budget_check` | `total_memory_gb ≤ peak_memory_gb` | 🔄 复用 kvsim `compute_capacity_limit` 模式 |
| `memory_headroom_gb` | `peak_memory_gb - total_memory_gb` | 🆕 新建 |

### 9.4 性能预测指标

参考 `kvsim_cli/kvsim/compute.py` 的 Prefill/Decode 稳态模型。

#### 9.4.1 Prefill 性能

| 指标 | 含义 | 复用情况 |
|------|------|----------|
| `G` (GFLOPs/token) | 每 token 计算量 | ✅ **直接复用** kvsim `compute_arch_stats` |
| `G_effective` | 量化后等效计算量（compute-bound 不变，但 memory-bound 时有效吞吐提升） | 🔄 改造 |
| `prefill_tok_per_s` | `K × MFU × 1e6 / G` | ✅ 复用 kvsim P 公式 |
| `prefill_latency_ms(seq)` | `seq × G / (K × MFU) × 1000` | ✅ 复用 kvsim |

#### 9.4.2 Decode 性能

| 指标 | 含义 | 复用情况 |
|------|------|----------|
| `max_batch_size` | `(HBM_avail - weight_gb) / kv_per_req_gb` | ✅ **直接复用** kvsim decode bs 公式 |
| `decode_tps` | `hbm_bw / (weight_gb/tp + kv_gb) × bs` | ✅ 复用 kvsim tps 公式 |
| `decode_mfu` | 实际/峰值计算利用率 | ✅ 复用 kvsim |
| `tpot_ms` | `1000 / (tps / bs)` | ✅ 复用 kvsim |

#### 9.4.3 量化收益预测

| 指标 | 含义 | 复用情况 |
|------|------|----------|
| `weight_gb_ratio` | `quant_weight / fp16_weight` | 🆕 新建 |
| `kv_ratio` | `H_quantized / H_fp16` | 🆕 新建（但公式来自 kvsim H 缩放） |
| `bs_gain` | 量化后 batch size 提升倍数 | 🔄 代入 kvsim decode 公式对比 |
| `throughput_gain` | 量化后 tps 提升倍数 | 🔄 代入 kvsim decode 公式对比 |
| `latency_gain` | 量化后 TPOT 改善比 | 🔄 代入 kvsim decode 公式对比 |

### 9.5 敏感度分析指标（全新）

kvsim 不涉及量化敏感度，此部分需全新建设。

| 指标 | 方法 | 用途 | 复用情况 |
|------|------|------|----------|
| `hessian_trace[i]` | Hessian 对角近似（Fisher） | 权重敏感度，输入混合精度 Planner | 🆕 新建 |
| `weight_magnitude[i]` | L2/Linf 范数 | 快速粗筛 | 🆕 新建 |
| `outlier_ratio[i]` | 超出 ±3σ 的参数比例 | 发现量化困难层 | 🆕 新建 |
| `activation_range[i]` | min/max/percentile(99.9) | 判断是否需要 SmoothQuant | 🆕 新建 |
| `layer_ppl_delta[i]` | 单层量化 → PPL 变化 | 最准确但最慢，可选 | 🆕 新建 |
| `kv_head_variance[i]` | 各 head 的 KV 统计离散度 | KV 量化策略（per-head vs per-tensor） | 🆕 新建 |
| `sensitivity_score[i]` | 综合分（加权聚合上述指标） | Planner 最终输入 | 🆕 新建 |

### 9.6 评估指标（Floor + 任务）

| 指标 | 评测方式 | 闸门阈值 | 复用情况 |
|------|----------|----------|----------|
| `ppl_wikitext` | WikiText-2 / C4 子集 | ≤ 5% 劣化 vs FP16 | 🆕 新建 |
| `mmlu_lite` | MMLU 精选子集 | 绝对下降 ≤ 2pt | 🆕 新建 |
| `task_score` | 按簇配置（代码/摘要/对话） | 下降 ≤ 1% | 🆕 新建 |
| `prefill_tok_s` | 实测 prefill 吞吐 | ≥ baseline 或 ≥ v{n-1} | 🔄 公式复用 kvsim，实测值来自 bench |
| `decode_tok_s` | 实测 decode 吞吐 | ≥ baseline 或 ≥ v{n-1} | 🔄 同上 |
| `peak_memory_actual` | 实测峰值内存 | ≤ `peak_memory_gb` | 🆕 实测采集 |
| `model_size_gb` | 量化后模型文件体积 | 信息指标，无闸门 | 🆕 新建 |

### 9.7 指标流转图

```text
┌─────────────────────────────────────────────────────────────────┐
│ 输入层                                                            │
│  model_arch (HF config)  +  hardware_config  +  peak_memory_gb  │
└───────────────┬──────────────────────┬──────────────────────────┘
                │                      │
                ▼                      ▼
┌──────────────────────────┐  ┌────────────────────────────┐
│ Profiler（纯函数）         │  │ 敏感度分析（需 calib 数据）   │
│ ├─ weight_bytes[i]       │  │ ├─ hessian_trace[i]        │
│ ├─ H / H_quantized       │  │ ├─ outlier_ratio[i]        │
│ ├─ G / linear_const      │  │ ├─ activation_range[i]     │
│ ├─ total_memory_gb       │  │ └─ sensitivity_score[i]    │
│ └─ budget_check (bool)   │  └─────────────┬──────────────┘
└───────────────┬──────────┘                │
                │                           │
                ▼                           ▼
┌─────────────────────────────────────────────────────────────┐
│ DeterministicPlanner                                         │
│  输入: sensitivity_score[], memory_budget, perf_target       │
│  输出: QuantPlan { layer_i → bit_width, kv_bits, method }   │
└───────────────────────────────┬─────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────┐
│ 性能预测（纯函数，复用 kvsim 公式）               │
│ ├─ predict_bs (max batch)                      │
│ ├─ predict_tps / tpot                          │
│ ├─ predict_prefill_latency                     │
│ └─ predict_total_memory                        │
└───────────────────────────────┬────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────┐
│ Evaluator（实测）                                │
│ ├─ ppl / mmlu / task_score                     │
│ ├─ actual prefill/decode tok/s                 │
│ └─ peak_memory_actual                          │
└───────────────────────────────┬────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────┐
│ SafetyGovernor                                  │
│  闸门: peak_memory_actual ≤ peak_memory_gb     │
│        ppl_delta ≤ 5%                          │
│        gain vs v{n-1} ≥ 0                      │
└────────────────────────────────────────────────┘
```

### 9.8 复用统计

| 类别 | ✅ 直接复用 | 🔄 改造复用 | 🆕 全新 |
|------|------------|------------|---------|
| 架构输入 | 8 项 | 0 | 1 项 |
| 内存计算 | 2 项 (H, linear_state) | 3 项 | 4 项 |
| 性能预测 | 6 项 (G, P, bs, tps, mfu, tpot) | 4 项 | 0 |
| 敏感度 | 0 | 0 | 7 项 |
| 评估 | 0 | 2 项 | 5 项 |
| **合计** | **16 项** | **9 项** | **17 项** |

---

## 10. 依赖

| 依赖 | 必需性 |
|------|--------|
| Python 3.11+ | 是 |
| PyTorch、Hugging Face Transformers | 是 |
| auto-gptq / autoawq | 量化后端，至少其一 |
| llama.cpp / ONNX Runtime | 实测，可选 |
| SQLite | 注册表 |

---

## 11. 文档修订

| 版本 | 日期 | 变更 |
|------|------|------|
| v0.1 Draft | 2026-05-18 | 初稿；确认混合智能原则 |
| v0.2 Draft | 2026-05-27 | 移除 PRD；合并工具与方法、依赖等技术内容 |
| v0.3 Draft | 2026-05-27 | 新增 §9 Profiler 指标体系；peak_memory 改为可配置；kvsim 复用映射 |
| v0.4 Draft | 2026-06-03 | §8.5 新增 QRPE 校准数据进化策略；Finetuning 阶段补入 FSM |
