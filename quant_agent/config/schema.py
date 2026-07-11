"""配置 schema — 所有配置结构的 dataclass 定义."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HardwareConfig:
    """目标硬件约束.

    凡是设为 None / 默认值的字段, ``config.hardware_detect.autodetect``
    会在 ``load_config`` 时自动探测并填充, 用户无需手填。
    显式在 YAML 里写过的值不会被覆盖, 仍可手动 override。
    """

    peak_memory_gb: float = 16.0
    target_platform: str = "mac_metal"        # 自动: nvidia_cuda / mac_metal
    compute_flops_tflops: Optional[float] = None   # 自动: 由 device name 查表
    memory_bandwidth_gbs: Optional[float] = None   # 自动: 由 device name 查表
    max_batch_size: int = 1
    target_seq_len: int = 2048
    # ---- 算子融合 / 内核选择 (kernel_backend 子系统使用) ----
    # 自动: torch.cuda.get_device_capability() → "8.7" / "8.6" / ...
    compute_capability: Optional[str] = None
    # 可选 override; None 时由 select_kernel 按 (已安装 + 批大小甜区 + 融合特性数) 自动排序
    kernel_backend_preference: Optional[list[str]] = None
    # 自动: 默认 <registry_dir>/kernel_lut_<platform>.json
    kernel_lut_path: Optional[str] = None
    # ---- 多 GPU / 互联 (可选, 自动检测) ----
    num_gpus: Optional[int] = None            # GPU 数量
    nvlink_bandwidth_gbs: Optional[float] = None  # NVLink 带宽 (GB/s)
    pcie_bandwidth_gbs: Optional[float] = None    # PCIe 带宽 (GB/s)


@dataclass
class ModelArchConfig:
    """模型架构参数 — 可从 HF config.json 解析或手动指定."""

    model_name_or_path: str = ""
    num_layers: int = 32
    hidden_size: int = 4096
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 14336
    vocab_size: int = 128256
    # MoE (可选)
    num_experts: Optional[int] = None
    experts_per_tok: Optional[int] = None
    moe_intermediate_size: Optional[int] = None
    # MLA (可选)
    kv_lora_rank: Optional[int] = None
    qk_rope_dim: Optional[int] = None
    # 层类型标注 (可选, 长度 = num_layers)
    layer_types: Optional[list[str]] = None


@dataclass
class QuantSearchSpace:
    """量化搜索空间.

    方法分类 (对应 ARCHITECTURE §8.2):
    权重量化: gptq, awq, rtn, smoothquant
    激活量化: w8a8, w4a16 (权重+激活联合)
    KV cache: kv_int8, kv_int4 (per-head / per-tensor scale)
    混合精度: 由 Planner 按层分配, 不是单独 method
    导出格式: gguf (llama.cpp 部署用)
    """

    weight_bits: list[int] = field(default_factory=lambda: [2, 3, 4, 8, 16])
    kv_bits: list[int] = field(default_factory=lambda: [4, 8, 16])
    methods: list[str] = field(default_factory=lambda: [
        "gptq",         # 基于 Hessian 的权重量化, 校准数据敏感, 精度最高
        "awq",          # 激活感知权重量化, 保护 salient channels
        "rtn",          # Round-to-Nearest, 最快但精度低
        "smoothquant",  # 激活平滑 + 权重量化联合, 适合 W8A8
        "bnb_nf4",      # bitsandbytes NF4, 适合 QLoRA 场景
        "gguf",         # llama.cpp GGUF 导出 (Q4_K_M / Q5_K_M / Q8_0 等)
    ])
    # GGUF 量化类型 (仅 method=gguf 时生效)
    gguf_types: list[str] = field(default_factory=lambda: [
        "q4_k_m", "q5_k_m", "q6_k", "q8_0",
    ])
    # 激活量化方案 (可选, 与权重量化组合)
    activation_scheme: Optional[str] = None  # None | w8a8 | w4a16 | dynamic_per_token
    # KV cache 量化策略
    kv_quant_granularity: str = "per_tensor"  # per_tensor | per_head | per_channel
    # 特殊层策略
    skip_layers: list[str] = field(default_factory=lambda: ["embed", "lm_head"])
    sensitive_layer_min_bits: int = 8


@dataclass
class TrainingConfig:
    """任务自适应微调配置 — 这是"越用越好用"的关键.

    三种策略:
    1. qlora:        量化基座 + LoRA 微调, 内存最省
    2. distillation: FP16 teacher → 量化 student 蒸馏
    3. qat:          量化感知训练, 模型在训练中学会补偿量化误差
    """

    enabled: bool = True
    strategy: str = "qlora"         # qlora | distillation | qat
    # LoRA 参数
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    # 训练参数
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    max_seq_len: int = 2048
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 4
    # 蒸馏参数 (strategy=distillation 时)
    distill_temperature: float = 2.0
    distill_alpha: float = 0.5      # task_loss × α + kd_loss × (1-α)
    teacher_model_path: Optional[str] = None  # None = 用原始 FP16 模型
    # 数据
    data_source: str = "calib_dir"   # calib_dir | quant_task
    quant_task: str = "simuhome"     # simuhome | chinatravel | matplot
    quant_task_data_path: str = "./eval/edge_task/SimuHome/data/benchmark"
    quant_task_query_types: list[str] = field(
        default_factory=lambda: ["qt1", "qt2", "qt3"]
    )
    quant_task_cases: list[str] = field(
        default_factory=lambda: ["feasible", "infeasible"]
    )
    min_samples_to_train: int = 50  # 至少积累这么多样本才启动训练
    max_train_samples: int = 10000
    validation_ratio: float = 0.1
    # LoRA 合并策略
    merge_lora_before_quant: bool = True  # True: 合并后再量化 (推荐)
    # 断点续跑: 若已存在同版本微调产物则复用, 跳过重复微调
    reuse_finetuned: bool = True
    # QAT (strategy=qat) 专用
    qat_use_lora: bool = True         # LoRA-QAT (冻结基座 + 只训 LoRA), False = 全参 QAT
    qat_target_bits: Optional[int] = None  # 无 quant_plan 时的兜底目标 bits (2/3/4)
    qat_export_mode: str = "adapter"  # adapter | merge_requant
    general_data_path: Optional[str] = None  # data_source=general 时的通用语料目录


@dataclass
class TaskEvalThresholds:
    """家电任务评估闸门阈值."""

    intent_accuracy_min: float = 0.90
    device_accuracy_min: float = 0.85
    slot_f1_min: float = 0.80
    response_quality_min: float = 0.70
    safety_score_min: float = 1.00
    overall_score_min: float = 0.80


@dataclass
class EvalConfig:
    """评估配置."""

    ppl_datasets: list[str] = field(default_factory=lambda: ["wikitext2"])
    ppl_data_dir: str = "./eval/general/wikitext2"
    ppl_max_samples: int = 128
    mmlu_enabled: bool = True
    mmlu_categories: list[str] = field(default_factory=lambda: ["stem", "humanities", "social_sciences", "other"])
    mmlu_max_samples: int = 200
    task_eval_enabled: bool = True
    task_eval_datasets: list[str] = field(default_factory=lambda: ["smart_home_commands"])
    task_eval_data_dir: str = "./eval/general"
    task_eval_max_samples: int = 500
    task_thresholds: TaskEvalThresholds = field(default_factory=TaskEvalThresholds)
    # 端侧任务评测 (MatPlot / ChinaTravel) 的数据路径
    matplot_data_dir: str = "./eval/edge_task/MatPlotAgent/eval_mini"
    chinatravel_data_dir: str = "./eval/edge_task/ChinaTravel/eval_mini"
    # 通用压缩评测 (MMLU/MNLI/QNLI/AdvGLUE/TruthfulQA)
    general_bench_enabled: bool = True
    general_bench_data_dir: str = "./eval/general/general_bench"
    general_bench_mmlu_ntrain: int = 0
    general_bench_seqlen: int = 2048
    general_bench_max_samples: int = 0  # 每个子评测最大样本数, 0=全部


@dataclass
class GovernorThresholds:
    """SafetyGovernor 闸门阈值."""

    ppl_degradation_max: float = 0.05
    mmlu_drop_max: float = 2.0
    task_score_drop_max: float = 0.01
    require_gain_vs_prev: bool = True
    canary_ratio: float = 0.05
    canary_monitor_seconds: int = 300


@dataclass
class TriggerConfig:
    """迭代触发条件."""

    drift_threshold: float = 0.1
    periodic_interval_hours: float = 24.0
    min_samples_for_drift: int = 100
    new_cluster_auto_trigger: bool = True


@dataclass
class AtomicQuantConfig:
    """原子量化配置 — 渐进压缩 + 神经元级精度控制 + 跳变检测.

    核心理念: top-down 探索。从 initial_bits 出发逐步往下压,
    用生命追踪验证每一步, 发现每层/每神经元的真实容忍极限。
    不预设最终精度 — 由闭环探索自动发现。
    """

    enabled: bool = True
    # ---- 渐进压缩 ----
    initial_bits: int = 8             # 探索起点 (首次量化的 bits)
    target_bits: int = 4              # 压缩目标 (尝试达到的最低 bits)
    min_bits: int = 2                 # 绝对下限
    max_compress_iterations: int = 5  # 最大渐进压缩轮数
    # ---- 神经元级保护 ----
    protect_ratio: float = 0.05
    outlier_threshold_sigma: float = 3.0
    smooth_alpha: float = 0.5
    # ---- 跳变检测 ----
    jump_detection_method: str = "iqr"  # 3sigma | iqr | mad
    trace_sample_count: int = 1
    # ---- KV cache 渐进压缩 ----
    kv_initial_bits: int = 8
    kv_target_bits: int = 4
    kv_default_granularity: str = "per_head"
    # ---- OOM-safe 执行 ----
    oom_safe_mode: bool = True
    fp_trace_enabled: bool = True
    fp_trace_max_length: int = 512
    cpu_fallback_on_oom: bool = True
    linear_row_chunk_size: int = 128
    weight_runtime_mode: str = "packed_fake_kernel"


@dataclass
class AgentConfig:
    """顶层 Agent 配置."""

    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    model: ModelArchConfig = field(default_factory=ModelArchConfig)
    search_space: QuantSearchSpace = field(default_factory=QuantSearchSpace)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    governor: GovernorThresholds = field(default_factory=GovernorThresholds)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    atomic: AtomicQuantConfig = field(default_factory=AtomicQuantConfig)
    # 路径
    registry_dir: str = "./registry"
    log_dir: str = "./logs"
    calib_data_dir: Optional[str] = None
    # LLM (M2+ 预留)
    llm_enabled: bool = False
    llm_model: Optional[str] = None
    # 原子管道 (链式追踪)
    use_atomic_pipeline: bool = False  # 是否启用链式追踪+原子量化管道
