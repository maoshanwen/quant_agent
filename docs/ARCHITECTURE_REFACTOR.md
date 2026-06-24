# 架构重构设计：从统计驱动到链式追踪

## 问题诊断

### 当前架构的核心问题

当前项目使用 **统计指标驱动** 的方式，存在以下问题：

1. **粗粒度分析**：`SensitivityAnalyzer` 只能做到层级统计，无法定位到具体神经元/通道
2. **批量操作**：`QuantModifier` (GPTQ/AWQ) 对整个模型或层操作，太粗糙
3. **缺失追踪**：`TraceCollector` 只是 stub，无法追踪单样本在流程中的变化
4. **整体评估**：评测只看平均值，无法知道哪些样本被劣化

### 用户反馈

> "不是盲目的使用指标，而是使用链式追踪法——对某一条数据查看这个的数据的整个流程的劣化表现以及针对性的表现。对于量化的对象和量化的方法肯定是使用特别细小的原子级别工具。"

## 新架构设计

### 核心思想转变

| 维度 | 当前 (统计驱动) | 新架构 (链式追踪) |
|------|---------------|-----------------|
| 分析粒度 | 层级统计 | 神经元/通道/Token级 |
| 数据追踪 | 批量平均 | 单样本全流程 |
| 量化操作 | 整体方法 (GPTQ/AWQ) | 原子操作组合 |
| 部署方式 | 整体替换 | 差分增量 |
| 评估方式 | 平均指标 | 分布+归因 |

## 新增模块

### 1. `tracer/` - 链式追踪系统

**目标**：追踪单条数据在流程中的完整轨迹

```
tracer/
├── sample_id.py          # 样本唯一标识 (user_id + timestamp)
├── trace_recorder.py     # 记录每个阶段的 embedding/activation 变化
├── degradation_locator.py # 定位劣化发生的具体层/神经元
├── trace_store.py        # 追踪数据存储
└── __init__.py
```

**核心接口**：

```python
class TraceRecorder:
    """记录单样本在各阶段的变化"""

    def record_stage(self, sample_id: SampleId, stage: str, data: dict):
        """记录某个阶段的状态
        - stage: "raw_input", "embedding", "layer_0", ..., "quantized", "output"
        - data: {"embedding": Tensor, "activation": Tensor, ...}
        """

    def get_trace(self, sample_id: SampleId) -> SampleTrace:
        """获取完整轨迹"""

    def find_degradation(self, sample_id: SampleId) -> list[DegradationPoint]:
        """找出劣化点
        返回: [{"layer": 12, "neuron": 256, "metric": "cos_sim", "delta": -0.23}]
        """

class SampleId:
    """样本唯一标识"""
    user_id: str
    timestamp: float
    seq_hash: str  # 内容 hash
```

### 2. `atomic/` - 原子级量化操作

**目标**：提供细粒度的、可组合的量化算子

```
atomic/
├── quant_ops.py          # 原子操作库
├── policy_engine.py     # 策略编排器
├── outlier_handler.py   # Token 级异常处理
├── channel_ops.py       # 通道级操作
└── __init__.py
```

**核心接口**：

```python
class QuantOps:
    """原子级量化算子库"""

    @staticmethod
    def quantize_tokens(weights, important_tokens: set, bits: int = 4):
        """Token 级量化：重要 token 高精度"""

    @staticmethod
    def quantize_channels(weights, channel_importance: Tensor, bits: int = 4):
        """Channel 级量化：根据重要性分配不同精度"""

    @staticmethod
    def quantize_neurons(weights, neuron_sensitivity: Tensor, bits: int = 4):
        """Neuron 级量化：高敏感度 neuron 高精度"""

class PolicyEngine:
    """根据诊断结果组合原子操作"""

    def compose_plan(self, diagnostics: AtomicDiagnostics) -> QuantPlan:
        """
        输入: per-neuron/channel/token 诊断结果
        输出: 精细化的量化计划
        """
```

### 3. `profiler/` 增强 - 原子级诊断

**目标**：从层級统计升级到神经元/通道/Token级分析

```
profiler/
├── neuron_sensitivity.py  # Per-neuron Fisher information
├── channel_snr.py         # Per-channel SNR 分析
├── token_error.py         # Per-token error analysis
└── atomic_diagnostics.py  # 综合诊断结果
```

**核心接口**：

```python
class NeuronSensitivity:
    """神经元级敏感度分析"""

    def compute_fisher_per_neuron(self, model, calib_data) -> Tensor:
        """计算每个神经元的 Fisher 信息
        返回: [num_layers, hidden_size] 的 importance 矩阵
        """

class ChannelSNR:
    """通道级信噪比分析"""

    def compute_snr_per_channel(self, model, calib_data) -> Tensor:
        """计算每个通道的信噪比"""

class TokenErrorAnalyzer:
    """Token 级错误分析"""

    def analyze_per_token_error(self, model, samples) -> dict:
        """分析哪些 token 对量化最敏感"""

@dataclass
class AtomicDiagnostics:
    """原子级诊断结果"""
    neuron_importance: Tensor  # [num_layers, hidden_size]
    channel_snr: Tensor         # [num_layers, num_heads]
    token_error: dict           # token_id -> error_score
```

### 4. `deployment/` - 增量部署系统

**目标**：支持差分更新和 A/B 验证

```
deployment/
├── diff_updater.py       # 差分更新
├── ab_tester.py          # A/B 测试
├── rollback.py           # 回滚机制
└── __init__.py
```

**核心接口**：

```python
class DiffUpdater:
    """差分更新：只更新变化的层"""

    def compute_diff(self, old_model, new_model, changed_layers: list[int]) -> DiffPatch:
        """计算差异"""

    def apply_patch(self, base_model, patch: DiffPatch) -> Model:
        """应用补丁"""

class ABTester:
    """同样本 A/B 测试"""

    def test_same_samples(self, model_a, model_b, sample_ids: list[SampleId]) -> ABResult:
        """用同样本测试两个版本"""

class RollbackManager:
    """版本快照和回滚"""

    def snapshot(self, model: Model) -> SnapshotId:
        """创建快照"""

    def rollback(self, snapshot_id: SnapshotId) -> Model:
        """回滚到指定版本"""
```

## 保留模块

### `executor/` 重构

**变化**：`QuantModifier` 从粗放操作转向调用 `atomic/` 的原子操作

```python
class GPTQModifier(QuantModifier):
    def quantize(self, model_path, layer_specs, calib_data_dir, output_dir):
        # 旧版：整体量化
        # 新版：调用原子操作库
        from quant_agent.atomic.quant_ops import QuantOps

        for layer_spec in layer_specs:
            if layer_spec.neuron_mask is not None:
                # 神经元级量化
                weights = QuantOps.quantize_neurons(
                    weights, layer_spec.neuron_importance, layer_spec.bits
                )
```

### `world/` 增强

**变化**：利用 `tracer/` 数据做更精准的触发

```python
class WorldModel:
    def detect_drift(self) -> bool:
        """基于单样本追踪检测漂移"""
        degraded_samples = self.trace_store.get_degraded_samples(
            threshold=0.1  # 性能下降 10%
        )
        return len(degraded_samples) > self.drift_threshold
```

## 数据流变化

### 旧数据流

```
批量数据 → 层级统计 → 混合精度 → 整体量化 → 平均评估
```

### 新数据流

```
单样本标记 → 全流程追踪 → 劣化定位 → 原子诊断 → 精准操作 → 增量部署
    ↓           ↓           ↓           ↓           ↓           ↓
 SampleId    Trace     Degradation  Atomic    QuantOps    DiffPatch
```

## 实现优先级

### Phase 1: 基础追踪
1. `SampleId` 设计
2. `TraceRecorder` 基础实现
3. `TraceStore` 简单存储

### Phase 2: 原子诊断
1. `NeuronSensitivity` 实现
2. `ChannelSNR` 实现
3. `AtomicDiagnostics` 数据结构

### Phase 3: 原子操作
1. `QuantOps` 基础算子
2. `PolicyEngine` 策略编排

### Phase 4: 增量部署
1. `DiffUpdater` 实现
2. `ABTester` 实现

### Phase 5: 集成
1. 修改 `executor/` 调用原子操作
2. 修改 `world/` 使用追踪数据
3. 更新配置和文档

## 配置变化

```yaml
# 新增配置项
tracer:
  enabled: true
  store_path: "traces/"
  sample_id_format: "{user_id}:{timestamp}:{seq_hash}"

atomic:
  neuron_level: true      # 启用神经元级量化
  channel_level: true     # 启用通道级量化
  token_level: true      # 启用 token 级量化

  # 异常值处理
  outlier:
    detection_method: "sigma3"  # sigma3 | isolation_forest
    handling: "separate"        # separate | high_precision

deployment:
  mode: "incremental"    # incremental | full
  diff_compression: true
  ab_test_samples: 100
```

## 总结

从 **"统计驱动的粗放量化"** 转向 **"链式追踪的原子操作"**：

1. **追踪单样本**：知道每条数据在流程中的变化
2. **精准定位**：知道问题在哪个层的哪个神经元
3. **原子操作**：用最细粒度的算子解决问题
4. **增量部署**：只变需要变的部分

这不是一个简单的模块添加，而是整个系统范式的转变。
