"""NeuronSensitivity — 神经元级敏感度分析.

计算每个神经元的 Fisher 信息矩阵，用于量化重要性。
"""

from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


class NeuronSensitivity:
    """神经元级敏感度分析器.

    计算每个神经元的 Fisher 信息矩阵对角线，作为量化重要性的指标。
    高 Fisher 信息的神经元对模型输出影响更大，需要更高精度。
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._fisher_matrices: dict[str, any] = {}

    def compute_fisher_per_layer(
        self,
        model,
        calib_dataloader,
        max_batches: int = 4,
    ) -> dict[int, list[float]]:
        """计算每层的神经元 Fisher 信息.

        Args:
            model: 模型
            calib_dataloader: 校准数据
            max_batches: 最多处理的 batch 数

        Returns:
            {layer_idx: [neuron_0_fisher, neuron_1_fisher, ...]}
        """
        try:
            import torch
        except ImportError:
            logger.error("PyTorch not available")
            return {}

        self._fisher_matrices = {}
        hooks = []

        # 为每个 Linear 层注册 hook
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and self._is_target_layer(name):
                layer_idx = self._extract_layer_idx(name)
                if layer_idx >= 0:
                    hook = self._make_fisher_hook(name, layer_idx, module)
                    hooks.append(module.register_forward_hook(hook))

        # 前向传播累积 Fisher 信息
        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(calib_dataloader):
                if i >= max_batches:
                    break
                self._forward_batch(model, batch)

        # 清理 hooks
        for h in hooks:
            h.remove()

        # 提取每层的 Fisher 对角线
        result = {}
        for name, fisher in self._fisher_matrices.items():
            layer_idx = self._extract_layer_idx(name)
            if layer_idx >= 0:
                # Fisher 对角线作为神经元重要性
                if hasattr(fisher, "diag"):
                    importance = fisher.diag().cpu().tolist()
                else:
                    importance = torch.diagonal(fisher).cpu().tolist()
                result[layer_idx] = importance

        return result

    def _make_fisher_hook(self, name: str, layer_idx: int, module):
        """创建累积 Fisher 信息的 hook."""
        import torch

        # 初始化 Fisher 矩阵（对角线）
        output_dim = module.out_features
        fisher = torch.zeros(output_dim, device=self.device)

        def hook_fn(module, input, output):
            x = input[0] if isinstance(input, tuple) else input

            # 计算梯度（模拟反向传播）
            # 这里简化：用输入的平方作为 Fisher 近似
            # 完整实现需要实际的反向传播
            if x.dim() == 3:  # [batch, seq, hidden]
                # 对 hidden 维度求和
                fisher_update = (x ** 2).sum(dim=[0, 1])  # [hidden]
            elif x.dim() == 2:  # [batch, hidden]
                fisher_update = (x ** 2).sum(dim=0)  # [hidden]
            else:
                return

            # 累积
            nonlocal fisher
            fisher = fisher + fisher_update

        # 保存 Fisher 的 closure
        def hook_with_capture(module, input, output):
            hook_fn(module, input, output)
            self._fisher_matrices[name] = fisher

        return hook_with_capture

    def _forward_batch(self, model, batch):
        """前向传播一个 batch."""
        import torch

        if isinstance(batch, dict):
            batch = {k: v.to(self.device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            model(**batch)
        else:
            model(batch.to(self.device))

    def _is_target_layer(self, name: str) -> bool:
        """判断是否是目标层."""
        target_keys = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        return any(k in name for k in target_keys)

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

    def compute_activation_variance(
        self,
        model,
        calib_dataloader,
        max_batches: int = 4,
    ) -> dict[int, list[float]]:
        """计算每层神经元的激活方差.

        方差大的神经元通常更重要。
        """
        try:
            import torch
        except ImportError:
            return {}

        activation_vars = {}
        hooks = []

        def make_hook(name):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                if out.dim() >= 2:
                    # 计算每个神经元的方差
                    var = out.var(dim=tuple(range(out.dim() - 1)))
                    layer_idx = self._extract_layer_idx(name)
                    if layer_idx >= 0:
                        if layer_idx not in activation_vars:
                            activation_vars[layer_idx] = []
                        activation_vars[layer_idx].append(var.cpu().tolist())
            return hook_fn

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and self._is_target_layer(name):
                hooks.append(module.register_forward_hook(make_hook(name)))

        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(calib_dataloader):
                if i >= max_batches:
                    break
                self._forward_batch(model, batch)

        for h in hooks:
            h.remove()

        # 聚合每层的方差
        result = {}
        for layer_idx, vars_list in activation_vars.items():
            # 平均多个 module 的方差
            max_len = max(len(v) for v in vars_list)
            padded = [v + [0] * (max_len - len(v)) for v in vars_list]
            avg_vars = [sum(vals) / len(vals) for vals in zip(*padded)]
            result[layer_idx] = avg_vars

        return result

    def compute_combined_importance(
        self,
        model,
        calib_dataloader,
        max_batches: int = 4,
        fisher_weight: float = 0.7,
        variance_weight: float = 0.3,
    ) -> dict[int, list[float]]:
        """结合 Fisher 和方差计算综合重要性."""
        fisher = self.compute_fisher_per_layer(model, calib_dataloader, max_batches)
        variance = self.compute_activation_variance(model, calib_dataloader, max_batches)

        result = {}
        all_layers = set(fisher.keys()) | set(variance.keys())

        for layer_idx in all_layers:
            f = fisher.get(layer_idx, [])
            v = variance.get(layer_idx, [])

            # 归一化
            if f:
                max_f = max(f)
                f = [val / max_f for val in f] if max_f > 0 else f
            if v:
                max_v = max(v)
                v = [val / max_v for val in v] if max_v > 0 else v

            # 加权组合
            max_len = max(len(f), len(v))
            combined = []
            for i in range(max_len):
                f_val = f[i] if i < len(f) else 0
                v_val = v[i] if i < len(v) else 0
                combined.append(fisher_weight * f_val + variance_weight * v_val)

            result[layer_idx] = combined

        return result
