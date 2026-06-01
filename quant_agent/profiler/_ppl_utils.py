"""PPL 计算辅助函数 — 供 sensitivity 逐层分析使用."""

from __future__ import annotations

import math


def compute_ppl_on_texts(model, tokenizer, texts: list[str], device: str = "cpu") -> float:
    """在给定文本上计算困惑度."""
    import torch

    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for text in texts:
        encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
        input_ids = encodings.input_ids.to(device)
        if input_ids.size(1) < 2:
            continue

        targets = input_ids.clone()
        with torch.no_grad():
            outputs = model(input_ids, labels=targets)

        nll = outputs.loss.item() * (input_ids.size(1) - 1)
        total_nll += nll
        total_tokens += input_ids.size(1) - 1

    if total_tokens == 0:
        return float("inf")
    return math.exp(total_nll / total_tokens)
