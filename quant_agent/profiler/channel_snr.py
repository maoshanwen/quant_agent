"""ChannelSNR — 通道级信噪比分析.

分析 attention heads 和 FFN channels 的信号质量。
"""

from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


class ChannelSNR:
    """通道级信噪比分析器.

    计算每个 attention head 和 FFN channel 的信噪比。
    高 SNR 的通道可以更激进地量化。
    """

    def __init__(self, device: str = "cpu"):
        self.device = device

    def compute_attention_head_snr(
        self,
        model,
        calib_dataloader,
        num_heads: int,
        head_dim: int,
        max_batches: int = 4,
    ) -> dict[int, list[float]]:
        """计算 attention heads 的信噪比.

        Args:
            model: 模型
            calib_dataloader: 校准数据
            num_heads: attention head 数量
            head_dim: 每个 head 的维度
            max_batches: 最多处理的 batch 数

        Returns:
            {layer_idx: [head_0_snr, head_1_snr, ...]}
        """
        try:
            import torch
        except ImportError:
            logger.error("PyTorch not available")
            return {}

        head_activations = {}
        hooks = []

        def make_kv_hook(name, layer_idx):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                # out shape: [batch, seq_len, num_heads, head_dim]
                if out.dim() == 4:
                    # 按 head 聚合
                    snr = self._compute_snr_per_head(out)
                    if layer_idx not in head_activations:
                        head_activations[layer_idx] = []
                    head_activations[layer_idx].append(snr)
            return hook_fn

        # 注册 KV projection 的 hooks
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                layer_idx = self._extract_layer_idx(name)
                if layer_idx >= 0 and any(k in name for k in ["k_proj", "v_proj"]):
                    hooks.append(module.register_forward_hook(make_kv_hook(name, layer_idx)))

        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(calib_dataloader):
                if i >= max_batches:
                    break
                self._forward_batch(model, batch)

        for h in hooks:
            h.remove()

        # 聚合结果
        result = {}
        for layer_idx, snr_list in head_activations.items():
            # 平均多个 module 和多个 batch 的 SNR
            num_heads_actual = len(snr_list[0]) if snr_list else num_heads
            avg_snr = [0.0] * num_heads_actual

            for snr in snr_list:
                for j, val in enumerate(snr):
                    avg_snr[j] += val

            avg_snr = [val / len(snr_list) for val in avg_snr]
            result[layer_idx] = avg_snr

        return result

    def _compute_snr_per_head(self, tensor):
        """计算每个 head 的 SNR."""
        import torch

        # tensor: [batch, seq, num_heads, head_dim]
        num_heads = tensor.shape[2]

        snr_list = []
        for h in range(num_heads):
            head_data = tensor[:, :, h, :]  # [batch, seq, head_dim]

            # 信号功率（均值）
            signal_power = head_data.mean().item()

            # 噪声功率（标准差）
            noise_power = head_data.std().item() + 1e-8

            # SNR (dB)
            snr = 10 * (torch.log10(torch.tensor(signal_power / noise_power)).item() if signal_power > 0 else -50)
            snr_list.append(max(snr, -50))  # 限制下限

        return snr_list

    def compute_ffn_channel_snr(
        self,
        model,
        calib_dataloader,
        max_batches: int = 4,
    ) -> dict[int, list[float]]:
        """计算 FFN channels 的信噪比.

        Args:
            model: 模型
            calib_dataloader: 校准数据
            max_batches: 最多处理的 batch 数

        Returns:
            {layer_idx: [channel_0_snr, channel_1_snr, ...]}
        """
        try:
            import torch
        except ImportError:
            return {}

        channel_activations = {}
        hooks = []

        def make_ffn_hook(name, layer_idx):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                # gate/up proj 输出: [batch, seq, intermediate]
                if out.dim() == 3:
                    # 计算每个 channel (中间层维度) 的 SNR
                    snr = self._compute_snr_per_channel(out)
                    if layer_idx not in channel_activations:
                        channel_activations[layer_idx] = []
                    channel_activations[layer_idx].append(snr)
            return hook_fn

        # 注册 FFN projection 的 hooks
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                layer_idx = self._extract_layer_idx(name)
                if layer_idx >= 0 and any(k in name for k in ["gate_proj", "up_proj"]):
                    hooks.append(module.register_forward_hook(make_ffn_hook(name, layer_idx)))

        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(calib_dataloader):
                if i >= max_batches:
                    break
                self._forward_batch(model, batch)

        for h in hooks:
            h.remove()

        # 聚合结果
        result = {}
        for layer_idx, snr_list in channel_activations.items():
            if not snr_list:
                continue
            num_channels = len(snr_list[0])
            avg_snr = [0.0] * num_channels

            for snr in snr_list:
                for j, val in enumerate(snr):
                    avg_snr[j] += val

            avg_snr = [val / len(snr_list) for val in avg_snr]
            result[layer_idx] = avg_snr

        return result

    def _compute_snr_per_channel(self, tensor):
        """计算每个 channel 的 SNR."""
        import torch

        # tensor: [batch, seq, channels]
        num_channels = tensor.shape[2]

        snr_list = []
        for c in range(num_channels):
            channel_data = tensor[:, :, c]  # [batch, seq]

            signal_power = channel_data.mean().item()
            noise_power = channel_data.std().item() + 1e-8

            snr = 10 * (torch.log10(torch.tensor(signal_power / noise_power)).item() if signal_power > 0 else -50)
            snr_list.append(max(snr, -50))

        return snr_list

    def _extract_layer_idx(self, name: str) -> int:
        """从名称中提取层索引."""
        parts = name.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    continue
        return -1

    def _forward_batch(self, model, batch):
        """前向传播一个 batch."""
        import torch

        if isinstance(batch, dict):
            batch = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            model(**batch)
        else:
            model(batch.to(self.device))

    def compute_combined_snr(
        self,
        model,
        calib_dataloader,
        num_heads: int,
        head_dim: int,
        max_batches: int = 4,
    ) -> dict:
        """计算综合的通道级 SNR."""
        attention_snr = self.compute_attention_head_snr(
            model, calib_dataloader, num_heads, head_dim, max_batches
        )
        ffn_snr = self.compute_ffn_channel_snr(model, calib_dataloader, max_batches)

        return {
            "attention": attention_snr,
            "ffn": ffn_snr,
        }
