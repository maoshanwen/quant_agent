"""链式追踪 - 样本量化前后的生命周期指标追踪.

核心创新：
- 追踪单个样本在量化前后的完整生命周期
- 设计有意义的指标体系
- 用大模型分析指标变化，自动诊断量化劣化

指标体系：
1. Embedding层：输入编码的相似度
2. 中间层：每层的activation统计（均值、方差、outliers）
3. Attention层：attention map的变化
4. 输出层：最终logits的差异

分析维度：
1. 劣化定位：哪一层开始出现显著差异？
2. 原因诊断：是outlier被过度量化？还是scaling不准确？
3. 原子级修复：给出具体的神经元/通道级别修复建议
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING, Callable
from enum import Enum

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


class MetricType(Enum):
    """指标类型."""
    SIMILARITY = "similarity"  # 相似度类指标
    DISTRIBUTION = "distribution"  # 分布类指标
    OUTLIER = "outlier"  # 异常值类指标
    ATTENTION = "attention"  # 注意力类指标
    OUTPUT = "output"  # 输出类指标


@dataclass
class LayerMetrics:
    """单层指标."""
    layer_idx: int
    layer_name: str

    # 相似度指标
    embedding_cosine_sim: Optional[float] = None  # embedding余弦相似度
    embedding_euclidean_dist: Optional[float] = None  # embedding欧氏距离

    # 分布指标
    activation_mean_diff: Optional[float] = None  # 激活均值差异
    activation_std_diff: Optional[float] = None  # 激活标准差差异
    activation_kl_div: Optional[float] = None  # 激活分布KL散度

    # 异常值指标（量化敏感的核心）
    outlier_ratio_fp: Optional[float] = None  # FP16的异常值比例
    outlier_ratio_quant: Optional[float] = None  # 量化的异常值比例
    outlier_magnitude_loss: Optional[float] = None  # 异常值幅度损失

    # 缩放因子相关
    scaling_factor_fp: Optional[float] = None  # FP16的缩放因子
    scaling_factor_quant: Optional[float] = None  # 量化的缩放因子
    scaling_error: Optional[float] = None  # 缩放误差

    # Attention指标（仅attention层）
    attention_map_diff: Optional[float] = None  # attention map差异
    attention_entropy_change: Optional[float] = None  # attention熵变化


@dataclass
class SampleTrace:
    """单个样本的完整追踪记录."""
    sample_id: str

    # 输入信息
    input_text: Optional[str] = None
    input_tokens: Optional[list] = None

    # 各层指标
    layer_metrics: list[LayerMetrics] = field(default_factory=list)

    # 最终输出
    output_logits_fp: Optional[any] = None
    output_logits_quant: Optional[any] = None
    output_similarity: Optional[float] = None

    # 劣化分析
    degradation_start_layer: Optional[int] = None  # 劣化开始的层
    primary_cause: Optional[str] = None  # 主要原因
    severity: Optional[float] = None  # 严重程度 (0-1)


@dataclass
class TraceAnalysis:
    """追踪分析结果."""
    sample_id: str
    summary: str  # 人类可读的总结
    degradation_layers: list[int]  # 劣化的层
    suspected_causes: list[str]  # 可能的原因
    recommended_fixes: list[str]  # 修复建议

    # 原子级修复建议
    atomic_fixes: dict = field(default_factory=dict)  # layer_idx -> fix_details


class ChainTraceRecorder:
    """链式追踪记录器.

    记录样本在量化前后的完整生命周期指标。
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.outlier_threshold = 6.0  # 异常值阈值（6倍标准差）

    def trace_sample(
        self,
        model_fp,
        model_quant,
        sample_id: str,
        input_data: dict,
        input_text: Optional[str] = None,
    ) -> SampleTrace:
        """追踪单个样本.

        Args:
            model_fp: FP16模型
            model_quant: 量化模型
            sample_id: 样本ID
            input_data: 输入数据
            input_text: 输入文本（可选，用于分析）

        Returns:
            样本追踪记录
        """
        logger.info(f"Tracing sample: {sample_id}")

        trace = SampleTrace(
            sample_id=sample_id,
            input_text=input_text,
        )

        # 收集各层指标
        layer_metrics = self._collect_layer_metrics(
            model_fp, model_quant, input_data
        )
        trace.layer_metrics = layer_metrics

        # 收集输出指标
        output_metrics = self._collect_output_metrics(
            model_fp, model_quant, input_data
        )
        trace.output_logits_fp = output_metrics["fp"]
        trace.output_logits_quant = output_metrics["quant"]
        trace.output_similarity = output_metrics["similarity"]

        # 分析劣化
        degradation_analysis = self._analyze_degradation(trace)
        trace.degradation_start_layer = degradation_analysis["start_layer"]
        trace.primary_cause = degradation_analysis["cause"]
        trace.severity = degradation_analysis["severity"]

        return trace

    def _collect_layer_metrics(
        self,
        model_fp,
        model_quant,
        input_data: dict,
    ) -> list[LayerMetrics]:
        """收集各层指标."""
        import torch

        layer_metrics = []
        fp_outputs = {}
        quant_outputs = {}

        # Hook函数
        def make_hook_fp(layer_idx, layer_name):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                fp_outputs[layer_idx] = {
                    "name": layer_name,
                    "activation": out.detach().cpu(),
                }
            return hook_fn

        def make_hook_quant(layer_idx, layer_name):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                quant_outputs[layer_idx] = {
                    "name": layer_name,
                    "activation": out.detach().cpu(),
                }
            return hook_fn

        # 注册hooks
        hooks_fp = []
        hooks_quant = []

        for name, module in model_fp.named_modules():
            if self._is_trackable_layer(module):
                layer_idx = self._get_layer_index(name)
                hooks_fp.append(module.register_forward_hook(
                    make_hook_fp(layer_idx, name)
                ))

        for name, module in model_quant.named_modules():
            if self._is_trackable_layer(module):
                layer_idx = self._get_layer_index(name)
                hooks_quant.append(module.register_forward_hook(
                    make_hook_quant(layer_idx, name)
                ))

        try:
            # 前向传播
            model_fp.eval()
            with torch.no_grad():
                _ = model_fp(**{k: v for k, v in input_data.items()
                              if isinstance(v, (torch.Tensor, int, float, bool))})

            model_quant.eval()
            with torch.no_grad():
                _ = model_quant(**{k: v for k, v in input_data.items()
                                 if isinstance(v, (torch.Tensor, int, float, bool))})

            # 计算各层指标
            for layer_idx in fp_outputs.keys():
                if layer_idx not in quant_outputs:
                    continue

                fp_data = fp_outputs[layer_idx]["activation"]
                quant_data = quant_outputs[layer_idx]["activation"]

                metrics = self._compute_layer_metrics(
                    layer_idx, fp_outputs[layer_idx]["name"], fp_data, quant_data
                )
                layer_metrics.append(metrics)

        except Exception as e:
            logger.warning(f"Failed to collect layer metrics: {e}")
        finally:
            for h in hooks_fp:
                h.remove()
            for h in hooks_quant:
                h.remove()

        return layer_metrics

    def _compute_layer_metrics(
        self,
        layer_idx: int,
        layer_name: str,
        fp_data,
        quant_data,
    ) -> LayerMetrics:
        """计算单层指标."""
        import torch

        metrics = LayerMetrics(layer_idx=layer_idx, layer_name=layer_name)

        # Flatten
        fp_flat = fp_data.flatten()
        quant_flat = quant_data.flatten()

        # 1. 相似度指标
        metrics.embedding_cosine_sim = self._cosine_similarity(fp_flat, quant_flat)
        metrics.embedding_euclidean_dist = torch.norm(fp_flat - quant_flat).item()

        # 2. 分布指标
        metrics.activation_mean_diff = (fp_flat.mean() - quant_flat.mean()).item()
        metrics.activation_std_diff = (fp_flat.std() - quant_flat.std()).item()
        metrics.activation_kl_div = self._kl_divergence(fp_flat, quant_flat)

        # 3. 异常值指标（核心）
        fp_outliers = self._detect_outliers(fp_flat)
        quant_outliers = self._detect_outliers(quant_flat)

        metrics.outlier_ratio_fp = (fp_outliers.sum().float() / len(fp_flat)).item()
        metrics.outlier_ratio_quant = (quant_outliers.sum().float() / len(quant_flat)).item()

        # 异常值幅度损失
        if fp_outliers.sum() > 0:
            fp_outlier_vals = fp_flat[fp_outliers]
            quant_outlier_vals = quant_flat[fp_outliers]  # 同一位置
            metrics.outlier_magnitude_loss = (
                torch.norm(fp_outlier_vals - quant_outlier_vals).item()
            )

        # 4. 缩放因子
        fp_max = fp_flat.abs().max().item()
        quant_max = quant_flat.abs().max().item()

        if fp_max > 0:
            metrics.scaling_factor_fp = fp_max
            metrics.scaling_factor_quant = quant_max
            metrics.scaling_error = abs(fp_max - quant_max) / fp_max

        return metrics

    def _detect_outliers(self, tensor: torch.Tensor) -> torch.Tensor:
        """检测异常值（超过阈值的值）."""
        mean = tensor.mean()
        std = tensor.std()
        threshold = mean + self.outlier_threshold * std
        return tensor.abs() > threshold

    def _cosine_similarity(self, a, b) -> float:
        """计算余弦相似度."""
        import torch
        return (a * b).sum() / (torch.norm(a) * torch.norm(b) + 1e-8).item()

    def _kl_divergence(self, p, q) -> float:
        """计算KL散度."""
        import torch
        import numpy as np

        # 归一化为概率分布
        p_hist = torch.histc(p, bins=50).float()
        q_hist = torch.histc(q, bins=50).float()

        p_prob = p_hist / (p_hist.sum() + 1e-8)
        q_prob = q_hist / (q_hist.sum() + 1e-8)

        # 避免除零
        p_prob = torch.clamp(p_prob, 1e-8, 1.0)
        q_prob = torch.clamp(q_prob, 1e-8, 1.0)

        kl = (p_prob * torch.log(p_prob / q_prob)).sum()
        return kl.item()

    def _collect_output_metrics(
        self,
        model_fp,
        model_quant,
        input_data: dict,
    ) -> dict:
        """收集输出指标."""
        import torch

        model_fp.eval()
        with torch.no_grad():
            fp_output = model_fp(**{k: v for k, v in input_data.items()
                                  if isinstance(v, (torch.Tensor, int, float, bool))})

        model_quant.eval()
        with torch.no_grad():
            quant_output = model_quant(**{k: v for k, v in input_data.items()
                                        if isinstance(v, (torch.Tensor, int, float, bool))})

        # 提取logits
        if hasattr(fp_output, "logits"):
            fp_logits = fp_output.logits.flatten()
            quant_logits = quant_output.logits.flatten()
        else:
            fp_logits = fp_output.flatten()
            quant_logits = quant_output.flatten()

        similarity = self._cosine_similarity(fp_logits, quant_logits)

        return {
            "fp": fp_output,
            "quant": quant_output,
            "similarity": similarity,
        }

    def _analyze_degradation(self, trace: SampleTrace) -> dict:
        """分析劣化.

        找出劣化开始的层和主要原因。
        """
        import numpy as np

        if not trace.layer_metrics:
            return {"start_layer": None, "cause": "unknown", "severity": 0.0}

        # 找出相似度突然下降的点
        similarities = [m.embedding_cosine_sim or 1.0 for m in trace.layer_metrics]

        # 计算相似度的梯度
        if len(similarities) > 1:
            sim_diffs = np.diff(similarities)
            # 找出下降最大的点
            max_drop_idx = np.argmin(sim_diffs)
            start_layer = trace.layer_metrics[max_drop_idx].layer_idx

            # 分析原因
            metrics = trace.layer_metrics[max_drop_idx]

            # 原因优先级：异常值 > 缩放 > 分布
            if metrics.outlier_magnitude_loss and metrics.outlier_magnitude_loss > 1.0:
                cause = "outlier_quantization"
            elif metrics.scaling_error and metrics.scaling_error > 0.1:
                cause = "scaling_inaccuracy"
            elif metrics.activation_kl_div and metrics.activation_kl_div > 0.5:
                cause = "distribution_shift"
            else:
                cause = "accumulated_error"

            severity = 1.0 - similarities[max_drop_idx]

        else:
            start_layer = None
            cause = "insufficient_data"
            severity = 0.0

        return {
            "start_layer": start_layer,
            "cause": cause,
            "severity": severity,
        }

    def _is_trackable_layer(self, module) -> bool:
        """判断是否是需要追踪的层."""
        return hasattr(module, "weight") or "Attention" in type(module).__name__

    def _get_layer_index(self, name: str) -> int:
        """从名称中提取层索引."""
        try:
            parts = name.split(".")
            for i, part in enumerate(parts):
                if part.isdigit():
                    return int(part)
            # 如果没有数字索引，用hash
            return hash(name) % 1000
        except:
            return hash(name) % 1000


class LLMTraceAnalyzer:
    """用大模型分析追踪结果.

    将追踪数据转换为可读的分析报告。
    """

    def __init__(self, client=None):
        """初始化.

        Args:
            client: 大模型客户端（可选）
        """
        self.client = client
        self.system_prompt = """你是一个模型量化分析专家。请分析以下样本在量化前后的指标变化。

你需要：
1. 找出量化劣化发生的位置
2. 分析可能的原因（outlier被过度量化、scaling不准确、分布偏移等）
3. 给出具体的修复建议（原子级：哪些神经元/通道需要特殊处理）

输出格式：
- 劣化层: ...
- 主要原因: ...
- 严重程度: ...
- 修复建议: ..."""

    def analyze(self, trace: SampleTrace) -> TraceAnalysis:
        """分析追踪记录.

        Args:
            trace: 样本追踪记录

        Returns:
            分析结果
        """
        # 构建分析提示
        prompt = self._build_analysis_prompt(trace)

        if self.client:
            # 用大模型分析
            response = self.client(prompt)
            return self._parse_response(response, trace)
        else:
            # 规则基分析
            return self._rule_based_analysis(trace)

    def _build_analysis_prompt(self, trace: SampleTrace) -> str:
        """构建分析提示."""
        lines = [
            f"样本ID: {trace.sample_id}",
            f"输入: {trace.input_text or '(无)'}",
            f"输出相似度: {trace.output_similarity:.3f}" if trace.output_similarity else "",
            "",
            "各层指标:",
        ]

        for m in trace.layer_metrics:
            lines.append(f"  Layer {m.layer_idx} ({m.layer_name}):")
            lines.append(f"    相似度: {m.embedding_cosine_sim:.3f}" if m.embedding_cosine_sim else "")
            lines.append(f"    异常值比例 FP/Quant: {m.outlier_ratio_fp:.3f}/{m.outlier_ratio_quant:.3f}"
                        if m.outlier_ratio_fp is not None else "")
            lines.append(f"    异常值损失: {m.outlier_magnitude_loss:.3f}"
                        if m.outlier_magnitude_loss is not None else "")
            lines.append(f"    缩放误差: {m.scaling_error:.3f}" if m.scaling_error else "")

        lines.extend([
            "",
            "请分析这个样本的量化劣化情况。"
        ])

        return "\n".join(lines)

    def _parse_response(self, response: str, trace: SampleTrace) -> TraceAnalysis:
        """解析大模型响应."""
        # 简单解析（实际可以更复杂）
        return TraceAnalysis(
            sample_id=trace.sample_id,
            summary=response,
            degradation_layers=[m.layer_idx for m in trace.layer_metrics
                               if m.embedding_cosine_sim and m.embedding_cosine_sim < 0.9],
            suspected_causes=[trace.primary_cause] if trace.primary_cause else [],
            recommended_fixes=[],
        )

    def _rule_based_analysis(self, trace: SampleTrace) -> TraceAnalysis:
        """规则基分析（fallback）。"""
        import numpy as np

        # 找出劣化层
        degradation_layers = []
        suspected_causes = []
        recommended_fixes = []
        atomic_fixes = {}

        for m in trace.layer_metrics:
            is_degraded = False
            cause = None
            fix = None

            # 检查异常值问题
            if m.outlier_magnitude_loss and m.outlier_magnitude_loss > 1.0:
                is_degraded = True
                cause = "outlier_quantization"
                fix = f"对Layer {m.layer_idx}的异常值神经元使用高精度（8-bit）"

            # 检查缩放问题
            elif m.scaling_error and m.scaling_error > 0.1:
                is_degraded = True
                cause = "scaling_inaccuracy"
                fix = f"调整Layer {m.layer_idx}的缩放因子"

            # 检查分布偏移
            elif m.activation_kl_div and m.activation_kl_div > 0.5:
                is_degraded = True
                cause = "distribution_shift"
                fix = f"对Layer {m.layer_idx}使用混合精度量化"

            if is_degraded:
                degradation_layers.append(m.layer_idx)
                if cause and cause not in suspected_causes:
                    suspected_causes.append(cause)
                if fix:
                    recommended_fixes.append(fix)
                    atomic_fixes[m.layer_idx] = {
                        "cause": cause,
                        "action": fix,
                    }

        summary = self._generate_summary(trace, degradation_layers, suspected_causes)

        return TraceAnalysis(
            sample_id=trace.sample_id,
            summary=summary,
            degradation_layers=degradation_layers,
            suspected_causes=suspected_causes,
            recommended_fixes=recommended_fixes,
            atomic_fixes=atomic_fixes,
        )

    def _generate_summary(
        self,
        trace: SampleTrace,
        degradation_layers: list[int],
        causes: list[str],
    ) -> str:
        """生成可读总结."""
        if not degradation_layers:
            return f"样本 {trace.sample_id} 量化后表现良好，无明显劣化。"

        lines = [
            f"样本 {trace.sample_id} 在量化后出现劣化：",
            f"- 劣化层: {degradation_layers}",
            f"- 可能原因: {', '.join(causes)}",
            f"- 严重程度: {trace.severity:.2%}" if trace.severity else "",
        ]

        return "\n".join(lines)


class AtomicQuantizationAdvisor:
    """原子级量化建议器.

    基于追踪分析，给出原子级（神经元/通道级）的量化建议。
    """

    def __init__(self):
        self.strategies = {
            "outlier_quantization": "high_precision_outliers",
            "scaling_inaccuracy": "adjust_scaling",
            "distribution_shift": "mixed_precision",
        }

    def generate_atomic_plan(
        self,
        analyses: list[TraceAnalysis],
        outlier_threshold: float = 6.0,
    ) -> dict:
        """生成原子级量化计划.

        Args:
            analyses: 多个样本的分析结果
            outlier_threshold: 异常值阈值

        Returns:
            原子级量化计划
        """
        # 统计各层的问题
        layer_issues = {}  # layer_idx -> issue_count

        for analysis in analyses:
            for layer_idx in analysis.degradation_layers:
                if layer_idx not in layer_issues:
                    layer_issues[layer_idx] = {"count": 0, "causes": {}}
                layer_issues[layer_idx]["count"] += 1

                for fix in analysis.atomic_fixes.values():
                    cause = fix.get("cause", "unknown")
                    if cause not in layer_issues[layer_idx]["causes"]:
                        layer_issues[layer_idx]["causes"][cause] = 0
                    layer_issues[layer_idx]["causes"][cause] += 1

        # 生成计划
        plan = {
            "high_precision_layers": [],  # 需要全局高精度的层
            "outlier_protection": {},  # layer -> outlier_threshold
            "scaling_adjustment": {},  # layer -> new_scale
            "mixed_precision_layers": {},  # layer -> precision_map
        }

        for layer_idx, issues in layer_issues.items():
            # 如果超过50%的样本在这个层有问题，整层高精度
            if issues["count"] > len(analyses) * 0.5:
                plan["high_precision_layers"].append(layer_idx)
            else:
                # 分析主要原因
                main_cause = max(issues["causes"].items(), key=lambda x: x[1])[0]
                strategy = self.strategies.get(main_cause, "default")

                if strategy == "high_precision_outliers":
                    plan["outlier_protection"][layer_idx] = {
                        "threshold": outlier_threshold,
                        "precision": 8,  # 8-bit for outliers
                    }
                elif strategy == "adjust_scaling":
                    plan["scaling_adjustment"][layer_idx] = {
                        "method": "per_channel",
                    }
                elif strategy == "mixed_precision":
                    plan["mixed_precision_layers"][layer_idx] = {
                        "default_bits": 4,
                        "sensitive_neurons_ratio": 0.1,  # 10%神经元用8-bit
                    }

        return plan
