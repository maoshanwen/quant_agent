"""核心数据类型 — Agent 各模块间流转的数据结构."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class ComponentQuantSpec:
    """单个组件的量化规格 — 量化的最小控制单元."""

    bits: int = 16              # 2 | 3 | 4 | 8 | 16
    group_size: int = 128       # 量化分组大小 (-1 = per-channel, 128 = per-group)
    symmetric: bool = True      # 对称 / 非对称量化
    scheme: str = "static"      # static | dynamic (dynamic_per_token)


@dataclass
class LayerQuantSpec:
    """单层量化规格 — 每个可量化对象独立控制.

    量化对象 (对应 ARCHITECTURE §8.3):
    - attn 投影: q_proj, k_proj, v_proj, o_proj (各自可以不同 bits)
    - MLP: gate_proj, up_proj, down_proj
    - KV cache: 推理时 K/V 的存储精度
    """

    layer_idx: int
    # 权重量化 — 按组件可以不同
    weight_bits: int = 16       # 该层的默认 weight bits
    q_proj_bits: Optional[int] = None   # None = 跟随 weight_bits
    k_proj_bits: Optional[int] = None
    v_proj_bits: Optional[int] = None
    o_proj_bits: Optional[int] = None
    gate_proj_bits: Optional[int] = None
    up_proj_bits: Optional[int] = None
    down_proj_bits: Optional[int] = None
    # KV cache 量化
    kv_bits: int = 16
    kv_granularity: str = "per_tensor"  # per_tensor | per_head | per_channel
    # 方法
    method: str = "rtn"         # gptq | awq | rtn | smoothquant | bnb_nf4 | gguf | skip
    group_size: int = 128
    # 激活量化 (可选, W8A8 等)
    activation_bits: Optional[int] = None  # None = 不量化激活

    def get_component_bits(self, component: str) -> int:
        """获取指定组件的实际 bits."""
        override = getattr(self, f"{component}_bits", None)
        return override if override is not None else self.weight_bits


@dataclass
class EmbeddingQuantSpec:
    """Embedding / LM head 量化规格."""

    embed_bits: int = 16        # embedding 层
    lm_head_bits: int = 16      # 输出层
    method: str = "skip"        # 通常保持高精度


@dataclass
class QuantPlan:
    """完整量化方案 — Planner 的输出.

    描述了对模型每个可量化对象的精度分配:
    1. 每层的每个组件可以有不同 bits (混合精度)
    2. KV cache 可以 per-head 不同精度
    3. Embedding / LM head 单独控制
    4. 全局激活量化方案 (W8A8 等)
    """

    plan_id: str = ""
    cluster_id: str = "default"
    model_name: str = ""
    layers: list[LayerQuantSpec] = field(default_factory=list)
    embedding: EmbeddingQuantSpec = field(default_factory=EmbeddingQuantSpec)
    # 全局设置
    activation_scheme: Optional[str] = None  # None | w8a8 | w4a16
    gguf_type: Optional[str] = None          # q4_k_m | q5_k_m | ...
    # 预估指标
    predicted_memory_gb: float = 0.0
    predicted_ppl_delta: float = 0.0
    predicted_tpot_ms: float = 0.0      # LUT-aware decode 单 token 延迟 (无 LUT 时为 0)
    predicted_decode_tps: float = 0.0   # 由 predicted_tpot_ms 推导
    # 元数据
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    source: str = "deterministic"  # deterministic | llm_candidate


@dataclass
class SensitivityProfile:
    """每层敏感度分析结果."""

    layer_idx: int
    weight_magnitude: float = 0.0       # L2 范数
    weight_linf: float = 0.0            # Linf 范数
    outlier_ratio: float = 0.0          # 超 ±3σ 的比例
    activation_min: float = 0.0
    activation_max: float = 0.0
    activation_p999: float = 0.0        # 99.9 percentile
    kv_head_variance: float = 0.0
    hessian_trace: float = 0.0
    sensitivity_score: float = 0.0      # 综合分


@dataclass
class MemoryEstimate:
    """内存估算结果."""

    weight_gb: float = 0.0
    kv_cache_gb: float = 0.0
    activation_gb: float = 0.0
    overhead_gb: float = 0.5
    total_gb: float = 0.0
    budget_gb: float = 16.0
    within_budget: bool = True


@dataclass
class PerfEstimate:
    """性能预测结果."""

    prefill_tok_per_s: float = 0.0
    prefill_latency_ms: float = 0.0
    decode_max_batch: int = 1
    decode_tps: float = 0.0
    decode_tpot_ms: float = 0.0


@dataclass
class EvalResult:
    """评估结果 — Evaluator 的输出."""

    ppl: float = 0.0
    ppl_baseline: float = 0.0
    ppl_delta: float = 0.0             # (ppl - baseline) / baseline
    mmlu_score: float = 0.0
    mmlu_baseline: float = 0.0
    mmlu_drop: float = 0.0             # baseline - score
    task_scores: dict[str, float] = field(default_factory=dict)
    task_baselines: dict[str, float] = field(default_factory=dict)
    general_bench: dict[str, float] = field(default_factory=dict)


@dataclass
class BenchResult:
    """硬件实测结果 — HardwareBench 的输出."""

    prefill_tok_per_s: float = 0.0
    decode_tok_per_s: float = 0.0
    peak_memory_gb: float = 0.0
    model_size_gb: float = 0.0
    platform: str = ""


@dataclass
class Verdict:
    """SafetyGovernor 裁决."""

    decision: str = "reject"    # publish_canary | reject | relax_retry
    reasons: list[str] = field(default_factory=list)
    failed_gates: list[str] = field(default_factory=list)
    relaxation_hint: Optional[str] = None


@dataclass
class ArtifactRecord:
    """注册表记录 — 一次量化迭代的完整产物."""

    artifact_id: str = ""
    cluster_id: str = "default"
    version: int = 0
    status: str = "candidate"   # candidate | canary | stable | rolled_back
    plan: Optional[QuantPlan] = None
    eval_result: Optional[EvalResult] = None
    bench_result: Optional[BenchResult] = None
    verdict: Optional[Verdict] = None
    model_path: str = ""
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    promoted_at: Optional[str] = None
    decision_log: list[str] = field(default_factory=list)


# ============================================================
# Modifier / Recipe 系统 (参考 llm-compressor Modifier 架构)
# ============================================================

@dataclass
class ModifierConfig:
    """单个量化 Modifier 的配置."""

    bits: int = 4
    group_size: int = 128
    symmetric: bool = True
    desc_act: bool = True           # GPTQ: activation ordering
    damp_percent: float = 0.01      # GPTQ: Hessian dampening
    num_calibration_samples: int = 128
    max_seq_length: int = 2048
    # SmoothQuant 特有
    smoothing_alpha: float = 0.5
    # GGUF 特有
    gguf_type: Optional[str] = None  # q4_k_m, q5_k_m, ...


@dataclass
class RecipeStep:
    """Recipe 中的一个步骤 — 指定 modifier + config + 目标层."""

    modifier_name: str = "rtn"      # gptq | awq | rtn | smoothquant | bnb_nf4 | gguf
    config: ModifierConfig = field(default_factory=ModifierConfig)
    target_layers: Optional[list[int]] = None  # None = 全部层


@dataclass
class QuantRecipe:
    """声明式的多步量化 pipeline.

    支持组合策略, 如: SmoothQuant 平滑 → GPTQ 量化权重。
    steps 按顺序执行, 后一步在前一步的结果上继续。
    """

    recipe_id: str = ""
    steps: list[RecipeStep] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())


# ============================================================
# Atomic quantization + diagnostic types
# ============================================================

@dataclass
class AtomicLayerPlan:
    """单层原子量化策略 — 神经元级精度控制.

    top-down 探索: 从高 bits 出发逐步压缩, base_bits 代表当前探索到的精度。
    high_bits 用于 outlier/重要神经元的补偿 (通常 = 上一轮的 base_bits)。
    """

    layer_idx: int
    base_bits: int = 16         # 当前探索精度 (从高往低压)
    high_bits: int = 16         # 补偿精度 (outlier/重要神经元)
    protect_mask: Optional[list[int]] = None
    smooth_mask: Optional[list[int]] = None
    method: str = "wsq"         # wsq | uniform | neuron_mixed | outlier_split | hadamard | neuron_adaptive
    jump_group_size: int = 64
    kv_bits: int = 16
    kv_granularity: str = "per_head"


@dataclass
class AtomicQuantPlan:
    """原子量化方案 — 全模型神经元级精度分配."""

    plan_id: str = ""
    cluster_id: str = "default"
    model_name: str = ""
    layers: list[AtomicLayerPlan] = field(default_factory=list)
    predicted_memory_gb: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    source: str = "atomic_policy"


@dataclass
class NeuronDiagnostic:
    """单个神经元的诊断结果."""

    neuron_idx: int
    importance: float = 0.0
    outlier_severity: float = 0.0
    quant_error_contribution: float = 0.0
    weight_mse: float = 0.0
    activation_mse: float = 0.0
    is_jump: bool = False


@dataclass
class LayerDiagnostic:
    """单层诊断结果 — 量化后误差 + 跳变检测."""

    layer_idx: int
    activation_mse: float = 0.0
    activation_cosine: float = 1.0
    kv_key_mse: float = 0.0
    kv_value_mse: float = 0.0
    param_perturbation: float = 0.0
    error_gradient: float = 0.0
    is_jump: bool = False
    jump_severity: float = 0.0
    top_error_neurons: list[NeuronDiagnostic] = field(default_factory=list)
    recommended_action: str = "ok"


@dataclass
class RemediationAction:
    """单层补救动作."""

    layer_idx: int
    action: str = "ok"  # compress | bump_bits | bump_kv | switch_method | add_smooth | skip_layer
    details: dict = field(default_factory=dict)


@dataclass
class DiagnosticReport:
    """量化诊断报告 — 生命追踪 + 跳变检测汇总."""

    layer_diagnostics: list[LayerDiagnostic] = field(default_factory=list)
    jump_layers: list[int] = field(default_factory=list)
    high_error_layers: list[int] = field(default_factory=list)
    compressible_layers: list[int] = field(default_factory=list)  # 误差极低, 可以继续压缩
    overall_activation_error: float = 0.0
    overall_kv_drift: float = 0.0
    overall_param_perturbation: float = 0.0
    remediation_actions: list[RemediationAction] = field(default_factory=list)
