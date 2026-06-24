#!/usr/bin/env python
"""运行跳变MVP实验的简化脚本.

这是一个简化版本，不需要加载完整的大模型，适合快速验证。

Usage:
    python scripts/run_jump_mvp.py
"""

import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("需要安装 PyTorch: pip install torch")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MockTransformerLayer(nn.Module):
    """模拟Transformer层，用于测试."""

    def __init__(self, hidden_size: int = 4096):
        super().__init__()
        self.hidden_size = hidden_size

        # 模拟Attention（简化结构）
        class MockAttention(nn.Module):
            def __init__(self, hs):
                super().__init__()
                self.q_proj = nn.Linear(hs, hs)
                self.k_proj = nn.Linear(hs, hs)
                self.v_proj = nn.Linear(hs, hs)
                self.o_proj = nn.Linear(hs, hs)

        self.self_attn = MockAttention(hidden_size)

        # 模拟FFN
        self.mlp_gate_proj = nn.Linear(hidden_size, hidden_size * 4)
        self.mlp_up_proj = nn.Linear(hidden_size, hidden_size * 4)
        self.mlp_down_proj = nn.Linear(hidden_size * 4, hidden_size)

    def forward(self, x):
        # 简化的前向传播
        batch, seq, hidden = x.shape

        # Self-attention（简化）
        attn = self.self_attn.q_proj(x)
        o = self.self_attn.o_proj(attn)

        # FFN（简化）
        gate = torch.sigmoid(self.mlp_gate_proj(x))
        up = self.mlp_up_proj(x)
        mlp_out = self.mlp_down_proj(gate * up)

        return x + o + mlp_out  # 残差连接


class MockModel(nn.Module):
    """模拟完整的Transformer模型."""

    def __init__(self, num_layers: int = 32, hidden_size: int = 4096):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size

        # Embedding
        self.embed_tokens = nn.Embedding(32000, hidden_size)

        # Transformer层
        self.layers = nn.ModuleList([
            MockTransformerLayer(hidden_size) for _ in range(num_layers)
        ])

        # 兼容真实模型的属性名
        self.model = type('obj', (object,), {'layers': self.layers})()

        # 输出层
        self.lm_head = nn.Linear(hidden_size, 32000, bias=False)

        # 模拟配置
        class Config:
            def __init__(self, hs):
                self.hidden_size = hs
        self.config = Config(hidden_size)

    def forward(self, input_ids, attention_mask=None):
        x = self.embed_tokens(input_ids)

        for layer in self.layers:
            x = layer(x)

        logits = self.lm_head(x)

        return type("Output", (), {"logits": logits})()


def create_mock_input(batch_size=1, seq_len=128, vocab_size=32000):
    """创建模拟输入."""
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def run_mock_experiment():
    """运行模拟实验."""
    from quant_agent.experiments.jump_threshold_mvp import (
        run_jump_threshold_mvp,
        print_results,
        save_results,
    )

    # 创建模拟模型（较小的规模，快速测试）
    logger.info("创建模拟模型...")
    model = MockModel(num_layers=16, hidden_size=512)  # 较小的模型
    model.eval()

    # 创建模拟输入
    input_data = create_mock_input()

    # 只测试前8层，加快速度
    test_layers = list(range(8))

    # 运行实验
    logger.info("开始MVP实验...")
    results = run_jump_threshold_mvp(
        model=model,
        model_name="mock_transformer_16x512",
        input_data=input_data,
        sample_id="mock_sample",
        quant_ratios=[0.2, 0.4, 0.6, 0.8, 1.0],  # 较少的比例点
        target_bits=4,
        layer_indices=test_layers,
        device="cpu",
    )

    # 打印结果
    print_results(results)

    # 保存结果
    output_path = "./results/jump_mvp_mock.json"
    save_results(results, output_path)

    return results


if __name__ == "__main__":
    results = run_mock_experiment()
    logger.info("实验完成！")
