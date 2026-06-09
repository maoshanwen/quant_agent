"""校准集管理 — 为量化提供校准数据.

参考 llm-compressor 的 get_calibration_dataloader 实现:
- DataCollatorWithTruncation: 截断到 batch 内最短, 避免 padding 浪费
- LengthAwareSampler: 按长度降序排列, 相似长度放一个 batch
- concatenate_data: 拼接短文本填满 max_seq_length, 避免短文本浪费 context
- 默认 512 samples (llm-compressor 经验值)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Optional

from ..config.schema import AgentConfig

logger = logging.getLogger(__name__)

DEFAULT_NUM_SAMPLES = 512
DEFAULT_MAX_SEQ_LENGTH = 2048


class CalibCurator:
    """校准数据策展器."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.data_dir = Path(config.calib_data_dir) if config.calib_data_dir else None

    def prepare(self, cluster_id: str) -> Optional[list]:
        """原始接口 — 返回 JSON 对象列表."""
        if self.data_dir is None or not self.data_dir.exists():
            logger.info("Calibration data directory is not configured; skipping calib load.")
            return []

        static_path = self.data_dir / f"{cluster_id}.jsonl"
        default_path = self.data_dir / "default.jsonl"

        for path in [static_path, default_path]:
            if path.exists():
                samples = self._load_jsonl(path)
                logger.info(f"Loaded {len(samples)} calib samples from {path}")
                return samples

        logger.warning(
            f"No calibration data found for cluster '{cluster_id}'. "
            "Using empty placeholder."
        )
        return []

    def prepare_dataloader(
        self,
        cluster_id: str,
        tokenizer,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        num_samples: int = DEFAULT_NUM_SAMPLES,
        batch_size: int = 1,
        shuffle: bool = True,
        concatenate_data: bool = False,
        collator: str = "truncation",
    ):
        """返回标准化的 DataLoader — 供量化引擎直接使用.

        Args:
            cluster_id: 数据集标识
            tokenizer: HuggingFace tokenizer
            max_seq_length: 最大序列长度
            num_samples: 采样数量
            batch_size: batch 大小
            shuffle: 是否打乱 (False 时使用 LengthAwareSampler)
            concatenate_data: 是否拼接短文本填满 context
            collator: "truncation" | "padding"
        """
        from torch.utils.data import DataLoader

        raw = self.prepare(cluster_id)
        if not raw:
            return None

        texts = [s.get("text", "") for s in raw if s.get("text")]
        if not texts:
            return None

        if concatenate_data:
            texts = self._concatenate_texts(texts, tokenizer, max_seq_length)

        encodings = [
            tokenizer(
                t, return_tensors="pt", truncation=True, max_length=max_seq_length,
            )
            for t in texts[:num_samples]
        ]

        dataset = CalibDataset(encodings)
        collate_fn = self._make_collate_fn(collator, tokenizer, max_seq_length)
        sampler = _make_sampler(dataset, num_samples, shuffle, batch_size)

        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=collate_fn,
        )

    def _concatenate_texts(
        self, texts: list[str], tokenizer, max_seq_length: int,
    ) -> list[str]:
        """拼接短文本填满 max_seq_length, 避免短文本浪费 context."""
        concatenated = []
        buffer = ""
        buffer_len = 0

        for text in texts:
            tok_len = len(tokenizer.encode(text, add_special_tokens=False))

            if buffer_len + tok_len >= max_seq_length:
                if buffer:
                    concatenated.append(buffer)
                buffer = text
                buffer_len = tok_len
            else:
                buffer = f"{buffer} {text}" if buffer else text
                buffer_len += tok_len

        if buffer:
            concatenated.append(buffer)

        return concatenated

    def _make_collate_fn(
        self, collator: str, tokenizer, max_seq_length: int,
    ) -> Callable:
        if collator == "truncation":
            return DataCollatorWithTruncation(tokenizer, max_seq_length)
        return DataCollatorWithPadding(tokenizer, max_seq_length)

    def _load_jsonl(self, path: Path) -> list:
        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        return samples


class CalibDataset:
    """简单包装 tokenized encodings 为 Dataset."""

    def __init__(self, encodings: list) -> None:
        self._data = encodings

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int):
        enc = self._data[idx]
        return {k: v.squeeze(0) for k, v in enc.items()}


class DataCollatorWithTruncation:
    """截断到 batch 内最短长度, 避免 padding 浪费.

    参考 llm-compressor 的 DataCollatorWithTruncation:
    每个 batch 的所有样本截断到该 batch 最短序列的长度。
    """

    def __init__(self, tokenizer, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        min_len = min(b["input_ids"].shape[-1] for b in batch)
        min_len = min(min_len, self.max_length)

        result = {}
        for key in batch[0]:
            stacked = torch.stack([b[key][:min_len] for b in batch])
            result[key] = stacked
        return result


class DataCollatorWithPadding:
    """Pad 到 batch 内最长."""

    def __init__(self, tokenizer, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        max_len = min(
            max(b["input_ids"].shape[-1] for b in batch),
            self.max_length,
        )

        result = {}
        for key in batch[0]:
            padded = []
            for b in batch:
                t = b[key]
                if t.shape[-1] < max_len:
                    pad_val = self.pad_id if key == "input_ids" else 0
                    pad = torch.full((max_len - t.shape[-1],), pad_val, dtype=t.dtype)
                    t = torch.cat([t, pad])
                else:
                    t = t[:max_len]
                padded.append(t)
            result[key] = torch.stack(padded)
        return result


class LengthAwareSampler:
    """按长度降序采样, 相似长度的放一个 batch.

    参考 llm-compressor 的 LengthAwareSampler:
    让相似长度的序列在同一个 batch, 减少 padding/truncation 浪费。
    """

    def __init__(self, dataset, batch_size: int = 1, num_samples: Optional[int] = None) -> None:
        lengths = []
        for i in range(len(dataset)):
            item = dataset[i]
            lengths.append((i, item["input_ids"].shape[-1]))

        lengths.sort(key=lambda x: x[1], reverse=True)

        if num_samples is not None:
            lengths = lengths[:num_samples]

        self._indices = [idx for idx, _ in lengths]

    def __iter__(self):
        return iter(self._indices)

    def __len__(self) -> int:
        return len(self._indices)


def _make_sampler(dataset, num_samples: int, shuffle: bool, batch_size: int):
    """创建采样器.

    shuffle=True → 随机采样 num_samples 个
    shuffle=False → LengthAwareSampler 按长度降序
    """
    from torch.utils.data import RandomSampler, SequentialSampler

    actual_len = min(len(dataset), num_samples)

    if shuffle:
        return RandomSampler(dataset, num_samples=actual_len)
    return LengthAwareSampler(dataset, batch_size=batch_size, num_samples=actual_len)
