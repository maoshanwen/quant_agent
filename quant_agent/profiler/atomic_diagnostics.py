"""AtomicDiagnostics — 原子级诊断综合分析.

整合神经元级、通道级、Token级的分析结果。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


@dataclass
class AtomicDiagnosticsResult:
    """原子级诊断结果.

    包含：
    - neuron_importance: [num_layers, hidden_size] 神经元重要性
    - channel_snr: {"attention": {layer_idx: [head_snr...]}, "ffn": {layer_idx: [channel_snr...]}}
    - token_error: {token_id: error_score}
    - layer_sensitivity: [num_layers] 层级敏感度
    """
    neuron_importance: dict[int, list[float]] = field(default_factory=dict)
    channel_snr: dict = field(default_factory=dict)
    token_error: dict[int, dict] = field(default_factory=dict)
    layer_sensitivity: list[float] = field(default_factory=list)

    # 元数据
    num_layers: int = 0
    hidden_size: int = 0
    num_heads: int = 0
    head_dim: int = 0

    def get_neuron_importance(self, layer_idx: int) -> list[float]:
        """获取某层的神经元重要性."""
        return self.neuron_importance.get(layer_idx, [])

    def get_attention_snr(self, layer_idx: int) -> list[float]:
        """获取某层的 attention head SNR."""
        attention = self.channel_snr.get("attention", {})
        return attention.get(layer_idx, [])

    def get_ffn_snr(self, layer_idx: int) -> list[float]:
        """获取某层的 FFN channel SNR."""
        ffn = self.channel_snr.get("ffn", {})
        return ffn.get(layer_idx, [])

    def get_sensitive_tokens(self, threshold: float = 0.5) -> set[int]:
        """获取对量化敏感的 token."""
        return {
            tid for tid, info in self.token_error.items()
            if info.get("error", 0) > threshold
        }

    def get_layer_sensitivity(self, layer_idx: int) -> float:
        """获取某层的敏感度."""
        if 0 <= layer_idx < len(self.layer_sensitivity):
            return self.layer_sensitivity[layer_idx]
        return 0.5

    def compute_layer_sensitivity_from_neurons(self) -> list[float]:
        """从神经元重要性计算层级敏感度."""
        if not self.neuron_importance:
            return []

        max_layer = max(self.neuron_importance.keys()) if self.neuron_importance else 0
        sensitivities = []

        for layer_idx in range(max_layer + 1):
            neuron_imp = self.neuron_importance.get(layer_idx, [])
            if neuron_imp:
                # 用该层重要神经元的比例作为敏感度
                important_ratio = sum(1 for v in neuron_imp if v > 0.7) / len(neuron_imp)
                sensitivities.append(important_ratio)
            else:
                sensitivities.append(0.5)

        self.layer_sensitivity = sensitivities
        return sensitivities


class AtomicDiagnosticsEngine:
    """原子级诊断引擎.

    整合各种原子级分析，生成综合诊断结果。
    """

    def __init__(self, device: str = "cpu"):
        from .neuron_sensitivity import NeuronSensitivity
        from .channel_snr import ChannelSNR
        from .token_error import TokenErrorAnalyzer

        self.neuron_analyzer = NeuronSensitivity(device=device)
        self.channel_analyzer = ChannelSNR(device=device)
        self.token_analyzer = TokenErrorAnalyzer(device=device)
        self.device = device

    def analyze(
        self,
        model,
        tokenizer,
        calib_dataloader,
        arch_config,
        max_batches: int = 4,
        enable_neuron: bool = True,
        enable_channel: bool = True,
        enable_token: bool = False,  # token 分析较慢
    ) -> AtomicDiagnosticsResult:
        """运行完整的原子级诊断.

        Args:
            model: 模型
            tokenizer: 分词器
            calib_dataloader: 校准数据
            arch_config: 模型架构配置
            max_batches: 最多处理的 batch 数
            enable_neuron: 是否启用神经元分析
            enable_channel: 是否启用通道分析
            enable_token: 是否启用 token 分析

        Returns:
            AtomicDiagnosticsResult 综合诊断结果
        """
        result = AtomicDiagnosticsResult(
            num_layers=arch_config.num_layers,
            hidden_size=arch_config.hidden_size,
            num_heads=arch_config.num_heads,
            head_dim=arch_config.head_dim,
        )

        # 1. 神经元级分析
        if enable_neuron:
            logger.info("Running neuron-level sensitivity analysis...")
            neuron_imp = self.neuron_analyzer.compute_combined_importance(
                model, calib_dataloader, max_batches
            )
            result.neuron_importance = neuron_imp

        # 2. 通道级分析
        if enable_channel:
            logger.info("Running channel-level SNR analysis...")
            channel_snr = self.channel_analyzer.compute_combined_snr(
                model,
                calib_dataloader,
                arch_config.num_heads,
                arch_config.head_dim,
                max_batches,
            )
            result.channel_snr = channel_snr

        # 3. Token 级分析（可选，较慢）
        if enable_token and tokenizer:
            logger.info("Running token-level error analysis...")
            # 准备测试文本
            test_texts = self._prepare_test_texts(calib_dataloader, tokenizer, num_samples=10)
            if test_texts:
                token_err = self.token_analyzer.analyze_per_token_error(
                    model, model, tokenizer, test_texts  # 用同一模型作为示例
                )
                result.token_error = token_err

        # 4. 计算层级敏感度
        if result.neuron_importance:
            result.layer_sensitivity = result.compute_layer_sensitivity_from_neurons()
        else:
            result.layer_sensitivity = [0.5] * arch_config.num_layers

        logger.info(f"Atomic diagnostics complete: {len(result.neuron_importance)} layers analyzed")
        return result

    def _prepare_test_texts(self, calib_dataloader, tokenizer, num_samples: int = 10) -> list[str]:
        """从校准数据准备测试文本."""
        texts = []
        count = 0

        for batch in calib_dataloader:
            if isinstance(batch, dict):
                input_ids = batch.get("input_ids")
                if input_ids is not None:
                    for seq in input_ids:
                        texts.append(tokenizer.decode(seq, skip_special_tokens=True))
                        count += 1
                        if count >= num_samples:
                            break

            if count >= num_samples:
                break

        return texts[:num_samples]

    def export_for_policy_engine(self, diagnostics: AtomicDiagnosticsResult) -> dict:
        """导出为 PolicyEngine 可用的格式."""
        from ..atomic.policy_engine import AtomicDiagnostics

        # 转换神经元重要性为列表格式
        neuron_list = []
        max_layer = diagnostics.num_layers
        for i in range(max_layer):
            neuron_list.append(diagnostics.get_neuron_importance(i))

        # 转换通道 SNR
        channel_list = []
        for i in range(max_layer):
            # 合并 attention 和 FFN 的 SNR
            attn_snr = diagnostics.get_attention_snr(i)
            ffn_snr = diagnostics.get_ffn_snr(i)
            # 简化：取平均
            max_len = max(len(attn_snr), len(ffn_snr))
            combined = []
            for j in range(max_len):
                attn_val = attn_snr[j] if j < len(attn_snr) else 0
                ffn_val = ffn_snr[j] if j < len(ffn_snr) else 0
                combined.append((attn_val + ffn_val) / 2)
            channel_list.append(combined)

        return AtomicDiagnostics(
            neuron_importance=neuron_list,
            channel_snr=channel_list,
            token_error={tid: info.get("error", 0) for tid, info in diagnostics.token_error.items()},
            layer_sensitivity=diagnostics.layer_sensitivity,
        )
