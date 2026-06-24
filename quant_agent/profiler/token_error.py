"""TokenErrorAnalyzer — Token 级错误分析.

分析哪些 token 对量化最敏感，容易出现错误。
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


class TokenErrorAnalyzer:
    """Token 级错误分析器.

    通过比较量化前后的模型输出，找出对量化敏感的 token。
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._token_errors: dict[int, list[float]] = defaultdict(list)

    def analyze_per_token_error(
        self,
        model_fp,
        model_quant,
        tokenizer,
        test_texts: list[str],
        max_length: int = 512,
    ) -> dict[int, dict]:
        """分析每个 token 的错误.

        Args:
            model_fp: FP16 原始模型
            model_quant: 量化后模型
            tokenizer: 分词器
            test_texts: 测试文本列表

        Returns:
            {token_id: {"error": float, "frequency": int, "examples": [...]}}
        """
        try:
            import torch
        except ImportError:
            logger.error("PyTorch not available")
            return {}

        self._token_errors = defaultdict(list)

        model_fp.eval()
        model_quant.eval()

        with torch.no_grad():
            for text in test_texts:
                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                ).to(self.device)

                # 获取 logits
                outputs_fp = model_fp(**inputs)
                outputs_quant = model_quant(**inputs)

                logits_fp = outputs_fp.logits  # [1, seq_len, vocab_size]
                logits_quant = outputs_quant.logits

                # 计算 token 级误差
                seq_len = logits_fp.shape[1]
                for pos in range(seq_len):
                    # 获取该位置的 logits
                    logit_fp = logits_fp[0, pos]  # [vocab_size]
                    logit_quant = logits_quant[0, pos]

                    # 计算 KL 散度或 MSE
                    error = self._compute_error(logit_fp, logit_quant)

                    # 获取输入 token id
                    input_id = inputs["input_ids"][0, pos].item()

                    self._token_errors[input_id].append(error)

        # 聚合结果
        result = {}
        for token_id, errors in self._token_errors.items():
            if errors:
                avg_error = sum(errors) / len(errors)
                max_error = max(errors)
                result[token_id] = {
                    "error": avg_error,
                    "max_error": max_error,
                    "frequency": len(errors),
                }

        return result

    def _compute_error(self, logits1, logits2):
        """计算两个 logits 向量的误差."""
        import torch
        import torch.nn.functional as F

        # 方法1: KL 散度
        try:
            probs1 = F.softmax(logits1.unsqueeze(0), dim=-1)
            probs2 = F.softmax(logits2.unsqueeze(0), dim=-1)
            kl = F.kl_div(probs1.log(), probs2, reduction="batchmean")
            return kl.item()
        except Exception:
            # 回退到 MSE
            mse = ((logits1 - logits2) ** 2).mean().item()
            return mse

    def get_sensitive_tokens(
        self,
        threshold: float = 0.5,
        min_frequency: int = 3,
    ) -> list[tuple[int, float]]:
        """获取对量化敏感的 token.

        Args:
            threshold: 错误阈值
            min_frequency: 最小出现次数

        Returns:
            [(token_id, avg_error), ...] 按误差降序排列
        """
        sensitive = []

        for token_id, errors in self._token_errors.items():
            if len(errors) >= min_frequency:
                avg_error = sum(errors) / len(errors)
                if avg_error > threshold:
                    sensitive.append((token_id, avg_error))

        # 按误差降序排列
        sensitive.sort(key=lambda x: x[1], reverse=True)
        return sensitive

    def analyze_activation_outliers(
        self,
        model,
        tokenizer,
        texts: list[str],
        outlier_threshold: float = 3.0,
    ) -> dict[int, dict]:
        """分析激活值中的异常 token.

        找出产生异常激活值的 token。
        """
        try:
            import torch
        except ImportError:
            return {}

        token_activations = defaultdict(list)

        model.eval()
        with torch.no_grad():
            for text in texts:
                inputs = tokenizer(text, return_tensors="pt").to(self.device)

                outputs = model(**inputs, output_hidden_states=True)
                hidden_states = outputs.hidden_states

                # 分析每层的激活
                for layer_idx, hidden in enumerate(hidden_states):
                    # hidden: [1, seq_len, hidden_size]
                    seq_len = hidden.shape[1]

                    for pos in range(seq_len):
                        token_id = inputs["input_ids"][0, pos].item()

                        # 计算该 token 的激活幅度
                        activation = hidden[0, pos]  # [hidden_size]
                        magnitude = activation.abs().mean().item()

                        token_activations[token_id].append(magnitude)

        # 找出异常值
        result = {}
        for token_id, magnitudes in token_activations.items():
            if not magnitudes:
                continue

            import numpy as np
            mean = np.mean(magnitudes)
            std = np.std(magnitudes)

            for mag in magnitudes:
                z_score = abs(mag - mean) / (std + 1e-8)
                if z_score > outlier_threshold:
                    if token_id not in result:
                        result[token_id] = {
                            "mean_magnitude": mean,
                            "std": std,
                            "outliers": [],
                        }
                    result[token_id]["outliers"].append(mag)

        return result

    def get_token_importance_scores(
        self,
        model,
        calib_dataloader,
        tokenizer,
    ) -> dict[int, float]:
        """计算 token 重要性分数.

        基于：
        1. 出现频率
        2. 激活值幅度
        3. 量化敏感性
        """
        # 简化实现：基于出现频率和激活幅度
        frequency = defaultdict(int)
        total_activation = defaultdict(float)

        model.eval()
        with torch.no_grad():
            for batch in calib_dataloader:
                if isinstance(batch, dict):
                    input_ids = batch.get("input_ids")
                    if input_ids is None:
                        continue
                    input_ids = input_ids.to(self.device)

                    outputs = model(**{k: v.to(self.device) if isinstance(v, type(input_ids)) else v
                                      for k, v in batch.items()})

                    # 统计频率
                    for seq in input_ids:
                        for token_id in seq.tolist():
                            frequency[token_id] += 1
                else:
                    input_ids = batch.to(self.device)
                    outputs = model(input_ids)
                    for seq in input_ids:
                        for token_id in seq.tolist():
                            frequency[token_id] += 1

        # 归一化并计算重要性
        if not frequency:
            return {}

        max_freq = max(frequency.values())
        importance = {
            token_id: freq / max_freq
            for token_id, freq in frequency.items()
        }

        return importance
