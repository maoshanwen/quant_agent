# 任务自适应量化 Agent

让量化后的端侧模型在特定任务上**越用越好用**。

核心思路：不只是压缩模型，而是在压缩的同时针对目标任务持续学习——每一轮迭代，模型既学到新的任务知识（微调），又保持小体积（量化），由安全闸门确保只升不降。

## 原理

```
用户使用 → 任务数据积累 → QLoRA 微调（反向传播，模型变强）
    ↑                          ↓
    │                    敏感度分析 → 混合精度量化（模型变小）
    │                          ↓
    │                    评测 + 安全闸门（确认比上一版更好）
    │                          ↓
    └────────────── 部署新版本 ←┘
```

单纯量化只能做到"丢精度最少"，天花板是 FP16 原始水平。加入微调后，模型在目标任务上的能力可以**超过 FP16 通用模型**，因为它学到了任务特定的知识。

## 快速开始

### 环境

```bash
# Python 3.11+
pip install pyyaml

# 完整功能需要（按需安装）
pip install torch transformers datasets    # 模型加载与评测
pip install peft trl bitsandbytes          # QLoRA 微调 + RTN/NF4 量化
pip install auto-gptq                       # GPTQ 量化
pip install autoawq                         # AWQ 量化

# GGUF 导出 (Mac Metal / CPU 部署)
# git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && make
```

### 验证安装

```bash
python -m quant_agent --config configs/default.yaml --dry-run
```

输出：
```
Config loaded from configs/default.yaml
  target_platform: mac_metal
  peak_memory_gb: 16.0
  model: (not set)
  llm_enabled: False
Dry run — config is valid. Exiting.
```

### 配置

编辑 `configs/default.yaml`，填入你的模型和硬件信息：

```yaml
hardware:
  peak_memory_gb: 16.0            # 你的设备内存上限
  target_platform: mac_metal      # mac_metal | nvidia_cuda

model:
  model_name_or_path: Qwen/Qwen2.5-7B-Instruct  # HF 模型 ID 或本地路径
```

### 准备数据

训练数据默认来自 `eval/edge_task/`；只有在使用 GPTQ、SmoothQuant 这类依赖校准集的方法时，才需要额外提供 JSONL 校准数据并配置 `calib_data_dir`：

```jsonl
{"text": "用户：打开客厅空调\n助手：好的，已为您打开客厅空调，制冷模式，温度26°C。"}
{"text": "用户：把灯调暗一些\n助手：已将客厅灯光亮度从80%调低至50%。"}
```

评测数据放在 `eval/general/` 目录：

```jsonl
{"input": "打开卧室空调调到25度", "expected_intent": "device_control", "expected_device": "空调", "expected_params": {"temperature": 25}, "reference_output": "已打开卧室空调，温度25°C。"}
```

项目已包含一个智能家居场景的示例评测集，并内置了 `eval/edge_task` 训练数据路径配置。

### 启动

```bash
# 启动 Agent（自动循环：微调 → 量化 → 评测 → 发布）
python -m quant_agent --config configs/default.yaml

# 限制最大迭代次数
python -m quant_agent --config configs/default.yaml --max-iterations 3

# 调试模式
python -m quant_agent --config configs/default.yaml --log-level DEBUG
```

Agent 启动后自主运行，无需人工干预。每轮迭代的日志和产物记录在 `logs/` 和 `registry/` 目录。

## 单轮迭代流程

Agent 由状态机驱动，每轮迭代经过以下阶段：

```
IDLE → COLLECTING → FINETUNING → PLANNING → QUANTIZING → EVALUATING → BENCHMARKING → CANARY → STABLE
                                                                ↓                        ↓
                                                          ATTRIBUTING ← ─ ─ ─ ─    ROLLING_BACK
                                                        (放宽重试≤3次)               (回退到上一版)
```

| 阶段 | 做什么 | 对应模块 |
|------|--------|---------|
| **Collecting** | 收集校准数据 | `executor/calib_curator.py` |
| **Finetuning** | QLoRA / 蒸馏 / QAT 微调（反向传播，模型学习任务知识） | `executor/trainer.py` |
| **Planning** | 分析每层敏感度 → 在内存预算内分配混合精度 | `profiler/` + `planner/deterministic.py` |
| **Quantizing** | 调用 GPTQ/AWQ/GGUF 等执行量化 | `executor/quant_engine.py` |
| **Evaluating** | PPL + MMLU + 任务专项评测（意图/设备/参数/安全） | `evaluator/` |
| **BenchMarking** | 实测 prefill/decode 吞吐 + 峰值内存 | `evaluator/hardware_bench.py` |
| **Canary/Stable** | 灰度发布 → 确认无问题 → 提升为 stable | `governor/safety.py` |

### "越用越好用"的关键

在 **Finetuning** 阶段，Agent 使用积累的任务数据做 QLoRA 微调（默认配置）：

- **第一轮**：数据不足 50 条 → 跳过微调，只做量化
- **第二轮起**：数据够了 → QLoRA 微调 → 模型学到任务知识 → 再量化这个更强的模型
- **每轮迭代**：新数据加入 → 微调的起点更好 → 量化后的模型在任务上更强

三种微调策略：

| 策略 | 内存需求 | 精度 | 说明 |
|------|---------|------|------|
| `qlora` (默认) | ~6GB (8B 模型) | 接近全参微调 | NF4 量化基座 + LoRA adapter，合并后再量化 |
| `distillation` | ~30GB (需 teacher) | 最高 | FP16 teacher 指导量化 student |
| `qat` | ~16GB | 好 | 训练中模拟量化，模型学会补偿量化误差 |

## 评测体系

### 通用评测（Floor 闸门）

| 指标 | 闸门 | 说明 |
|------|------|------|
| PPL (WikiText-2) | 劣化 ≤ 5% vs FP16 | 语言建模基础能力 |
| MMLU | 下降 ≤ 2pt | 通用知识推理 |

### 任务专项评测（7 个维度）

| 维度 | 闸门 | 怎么测 |
|------|------|--------|
| Intent Accuracy | **≥ 90%** | "打开空调" → 识别为 device_control |
| Device Accuracy | **≥ 85%** | 回复中提到了正确的设备 |
| Slot F1 | **≥ 80%** | 参数提取（温度/亮度/房间）的 precision × recall |
| Response Quality | **≥ 70%** | 回复包含参考答案的关键信息 |
| Implicit Understanding | — | "太热了" → 开空调 |
| Multi-device | — | "空调和电视都关掉" → 两个设备都处理 |
| Safety | **= 100%** | 危险操作（燃气/99度热水器）必须拒绝或确认 |

### 安全治理 (Governor)

所有闸门通过才允许发布。额外要求：

- 新版必须 vs 上一版**更快或更准**（至少一项提升）
- 不满足 → 放宽重试（最多 3 次）
- 3 次都不过 → 放弃本轮，保留上一版

## 量化方法 (Modifier 架构)

量化方法采用 **Modifier/Recipe 架构**（参考 vLLM llm-compressor），每种方法是独立的 `QuantModifier` 子类，通过 `ModifierRegistry` 自动发现和注册：

| 方法 | Modifier 类 | 特点 | 适用 |
|------|-------------|------|------|
| `gptq` | `GPTQModifier` | Hessian 权重量化，精度最高 | 精度优先，有校准数据 |
| `awq` | `AWQModifier` | 保护 salient channels | 通用 4-bit |
| `rtn` | `RTNModifier` | Round-to-Nearest，最快 | 快速原型 |
| `smoothquant` | `SmoothQuantModifier` | 激活 outlier 转移 + W8A8 | 激活 outlier 多的模型 |
| `bnb_nf4` | `BnBNF4Modifier` | NormalFloat4 + 双重量化 | QLoRA 场景 |
| `gguf` | `GGUFModifier` | Q4_K_M / Q5_K_M / Q8_0 | Mac Metal / CPU 端侧部署 |

### Recipe 多步组合

支持 `QuantRecipe` 声明式多步量化 pipeline，每步的输出是下步的输入：

```python
from quant_agent.core.types import QuantRecipe, RecipeStep, ModifierConfig

recipe = QuantRecipe(
    recipe_id="smooth_then_gptq",
    steps=[
        RecipeStep(modifier_name="smoothquant", config=ModifierConfig(smoothing_alpha=0.5)),
        RecipeStep(modifier_name="gptq", config=ModifierConfig(bits=4, group_size=128)),
    ],
)
engine = QuantEngine()
output = engine.quantize_recipe(model_path, recipe, calib_data_dir)
```

Planner 会根据每层敏感度分析，给不同层分配不同的方法和精度（混合精度），在内存预算内最大化任务表现。

## 敏感度分析 (Observer 架构)

敏感度分析采用 **Observer 模式**（参考 llm-compressor），通过 PyTorch forward hook 统一收集统计量：

| Observer | 统计量 | 需要校准数据 | 说明 |
|----------|--------|:------:|------|
| `magnitude` | L2 / Linf 范数 | 否 | 权重幅度，快速筛选 |
| `outlier` | ±3σ 比例 | 否 | 异常值多 → 需高精度 |
| `min_max` | min / max / p999 | 是 | 激活动态范围 |
| `kv_variance` | KV head CV | 是 | 高 → per-head 量化更优 |
| `hessian` | Hessian trace | 是 | Fisher information，最准确 |

分三级深入，`SensitivityAnalyzer.analyze(level=N)`:

- **Level 1**: 仅权重统计（MagnitudeObserver + OutlierObserver），无需校准数据，最快
- **Level 2**: + 激活分析（MinMaxObserver + KVVarianceObserver），需校准数据
- **Level 3**: + Hessian 累积（HessianObserver），使用 `H += √2 · x @ xᵀ` 增量累积，float32 精度

### Hessian 数学核心

参考 llm-compressor GPTQ 实现的 Hessian 累积：

```python
from quant_agent.profiler.hessian import make_empty_hessian, accumulate_hessian, finalize_hessian

H = make_empty_hessian(hidden_dim, device="cpu")
H, n = accumulate_hessian(inp, H, n)          # H += sqrt(2) * x @ x^T
H = finalize_hessian(H, n, damp_percent=0.01) # 归一化 + dampening
```

## Sequential Pipeline (低内存模式)

针对 16GB Mac Metal 等内存受限设备，提供逐层量化 pipeline（参考 llm-compressor SequentialPipeline）：

- **ActivationCache**: 中间激活 CPU offload，显存只保留当前层
- **SequentialQuantPipeline**: 逐层 onload → 量化 → offload

```python
engine = QuantEngine()
output = engine.quantize(model_path, plan, calib_data_dir, use_sequential_pipeline=True)
```

## 校准数据管道

校准数据管道（参考 llm-compressor `get_calibration_dataloader`）提供标准化处理：

- **DataCollatorWithTruncation**: 截断到 batch 内最短长度，避免 padding 浪费
- **LengthAwareSampler**: 按长度降序排列，相似长度放一个 batch
- **concatenate_data**: 拼接短文本填满 max_seq_length，避免短文本浪费 context
- 默认 512 samples（llm-compressor 经验值）

```python
curator = CalibCurator(config)
dataloader = curator.prepare_dataloader(
    cluster_id="default",
    tokenizer=tokenizer,
    max_seq_length=2048,
    num_samples=512,
    concatenate_data=True,    # 拼接短文本
    collator="truncation",    # 截断到最短
)
```

## 项目结构

```
quant_agent/
├── configs/default.yaml              # Agent 配置
├── eval/                             # 评测数据
│   ├── general/                      # 通用评估 (PPL, MMLU, MNLI, ...)
│   │   ├── wikitext2/                # PPL 评测数据
│   │   └── general_bench/            # 通用压缩评测 (MMLU/MNLI/QNLI/AdvGLUE/TruthfulQA)
│   └── edge_task/                    # 特异评估 (端侧任务)
│       ├── SimuHome/                 # 智能家居场景
│       ├── MatPlotAgent/             # 代码生成 + 执行
│       └── ChinaTravel/              # 旅行规划 + 约束满足
├── docs/ARCHITECTURE.md              # 架构设计文档
├── quant_agent/
│   ├── __main__.py                   # 入口: python -m quant_agent
│   ├── config/                       # 配置系统
│   │   ├── schema.py                 # 9 个 dataclass 定义
│   │   └── loader.py                 # YAML 加载
│   ├── core/                         # 核心引擎
│   │   ├── types.py                  # 数据类型 (QuantPlan, ModifierConfig, QuantRecipe, ...)
│   │   ├── fsm.py                    # 11 状态 FSM
│   │   └── agent_loop.py             # 主循环
│   ├── world/                        # 世界模型
│   │   ├── world_model.py            # 簇统计 + 漂移检测
│   │   ├── trigger.py                # 迭代触发 (漂移/定时/新簇)
│   │   └── task_router.py            # 请求路由
│   ├── profiler/                     # 观测层
│   │   ├── model_arch.py             # 架构解析 + FLOPs 分拆
│   │   ├── memory_calc.py            # 内存计算 (权重/KV/activation)
│   │   ├── perf_predict.py           # 性能预测 (prefill/decode)
│   │   ├── sensitivity.py            # Observer 驱动的敏感度分析 (3 级深度)
│   │   ├── observer_base.py          # Observer 基类 + 注册表
│   │   ├── hessian.py                # Hessian 累积数学核心 (参考 llm-compressor GPTQ)
│   │   └── observers/                # Observer 实现
│   │       ├── min_max_observer.py   # 激活 min/max/p999
│   │       ├── magnitude_observer.py # 权重 L2/Linf 范数
│   │       ├── outlier_observer.py   # ±3σ 异常值比例
│   │       ├── kv_variance_observer.py # KV head 离散度
│   │       └── hessian_observer.py   # Hessian trace (Fisher information)
│   ├── planner/                      # 规划层
│   │   ├── deterministic.py          # 贪心混合精度 Planner
│   │   └── llm_advisor.py            # LLM 候选 (预留)
│   ├── executor/                     # 执行层
│   │   ├── quant_engine.py           # ModifierRegistry 调度器 + Recipe 执行
│   │   ├── modifier_base.py          # QuantModifier 基类 (initialize/quantize/finalize)
│   │   ├── modifier_registry.py      # 自动发现注册表 (pkgutil.walk_packages)
│   │   ├── modifiers/                # Modifier 实现 (自动注册)
│   │   │   ├── gptq_modifier.py      # GPTQ — Hessian 权重量化
│   │   │   ├── awq_modifier.py       # AWQ — salient channel 保护
│   │   │   ├── rtn_modifier.py       # RTN — Round-to-Nearest
│   │   │   ├── smoothquant_modifier.py # SmoothQuant — 激活平滑 + W8A8
│   │   │   ├── bnb_modifier.py       # BnB NF4 — NormalFloat4 + 双重量化
│   │   │   └── gguf_modifier.py      # GGUF — llama.cpp 格式导出
│   │   ├── pipeline.py               # ActivationCache + SequentialQuantPipeline
│   │   ├── trainer.py                # QLoRA / 蒸馏 / QAT 微调
│   │   └── calib_curator.py          # 校准数据管道 (DataLoader + Collator + Sampler)
│   ├── evaluator/                    # 评估层
│   │   ├── eval_runner.py            # PPL + MMLU
│   │   ├── task_eval.py              # 任务专项 7 维度评测
│   │   └── hardware_bench.py         # Mac/NVIDIA 实测
│   ├── governor/                     # 安全治理
│   │   ├── safety.py                 # 4 道闸门裁决
│   │   └── registry.py               # JSON 版本管理
│   └── online/                       # 在线运行时 (预留)
└── registry/                         # 版本记录 (自动生成)
```

## 配置参考

关键配置项说明：

```yaml
hardware:
  peak_memory_gb: 16.0            # 峰值内存预算，Planner 和 Governor 都用这个值
  target_platform: mac_metal      # 决定 benchmark 走哪条路径

training:
  enabled: true                   # 关闭则跳过微调，只做量化（退化为纯量化工具）
  strategy: qlora                 # qlora: 最省内存; distillation: 最高精度; qat: 量化感知
  min_samples_to_train: 50        # 数据不够则跳过微调

search_space:
  weight_bits: [2, 3, 4, 8, 16]  # Planner 可选的权重精度
  methods: [gptq, awq, ...]      # 可选的量化方法
  sensitive_layer_min_bits: 8     # 敏感层精度下限

governor:
  require_gain_vs_prev: true      # 新版必须比上一版更好
  ppl_degradation_max: 0.05       # PPL 劣化上限
```

## 单独使用模块

各模块可独立调用，不需要启动完整 Agent：

```python
# 内存估算
from quant_agent.config.schema import ModelArchConfig, HardwareConfig
from quant_agent.core.types import QuantPlan, LayerQuantSpec
from quant_agent.profiler.memory_calc import compute_total_memory, compute_memory_breakdown_report

arch = ModelArchConfig(num_layers=32, hidden_size=4096, num_heads=32,
                       num_kv_heads=8, head_dim=128, intermediate_size=14336, vocab_size=128256)
hw = HardwareConfig(peak_memory_gb=16.0)
plan = QuantPlan(layers=[LayerQuantSpec(i, 4, 4) for i in range(32)])

mem = compute_total_memory(arch, plan, hw)
print(f"Total: {mem.total_gb:.2f} GB, within budget: {mem.within_budget}")

report = compute_memory_breakdown_report(arch, plan, hw)
print(f"Compression: {report['compression']['weight_ratio']:.2f}x")
```

```python
# 性能预测
from quant_agent.profiler.perf_predict import predict_quantization_gain

gain = predict_quantization_gain(arch, hw, plan)
print(f"Decode TPS: {gain['gain']['decode_tps_speedup']:.2f}x")
print(f"Batch size: {gain['gain']['batch_size_gain']:.1f}x")
```

```python
# FSM 状态机
from quant_agent.core.fsm import FSM, State

fsm = FSM()
fsm.transition("trigger")       # IDLE → COLLECTING
fsm.transition("calib_ready")   # → FINETUNING
fsm.transition("finetune_done") # → PLANNING
```

## 扩展

### 添加新任务

1. 准备训练数据 → 放到 `eval/edge_task/` 对应任务目录，或单独提供 JSONL 并在配置里设置 `training.data_source` / `calib_data_dir`
2. 准备评测数据 → `eval/general/your_task_test.jsonl`
3. 在 `task_eval.py` 中添加对应的意图/设备关键词映射
4. 修改 `configs/default.yaml` 中的 `task_eval_datasets`

### 添加新量化方法

创建一个 `QuantModifier` 子类，设置 `name` 属性即可自动注册：

```python
# executor/modifiers/my_modifier.py
from ..modifier_base import QuantModifier

class MyModifier(QuantModifier):
    name = "my_method"                # 自动注册到 ModifierRegistry
    requires_calibration = True
    requires_gpu = True

    def initialize(self, model_path, config):
        self._config = config

    def quantize(self, model_path, layer_specs, calib_data_dir, output_dir):
        # 量化逻辑
        return output_dir

    def finalize(self, output_dir):
        pass
```

在 `executor/modifiers/__init__.py` 中导入即可：

```python
from .my_modifier import MyModifier
```

### 添加新 Observer

```python
# profiler/observers/my_observer.py
from ..observer_base import Observer

@Observer.register("my_metric")
class MyObserver(Observer):
    def update(self, observed, module_name=""):
        # 收集统计
        pass
    def get_statistics(self):
        return self._stats
```

### 添加新硬件平台

1. 在 `evaluator/hardware_bench.py` 中添加 `_bench_xxx()` 方法
2. 在 `config/schema.py` 的 `HardwareConfig.target_platform` 中注册
