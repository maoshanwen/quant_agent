"""Abstract base class for all quant_task benchmark tasks."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    task_name: str
    task_id: str
    scores: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    response: str = ""


class BaseTask(ABC):
    """Every benchmark adapter must implement these three methods."""

    name: str = "base"

    @abstractmethod
    def load_data(self, data_path: str, num_samples: int, **kwargs) -> list[dict]:
        """Load benchmark items and return a list of dicts."""

    @abstractmethod
    def build_prompt(self, item: dict) -> list[dict]:
        """Build OpenAI-style messages for a single item."""

    @abstractmethod
    def evaluate(self, item: dict, response: str) -> EvalResult:
        """Score the model response against ground truth."""

    def run_item(self, item: dict, llm_client, **kwargs) -> EvalResult:
        messages = self.build_prompt(item)
        response = llm_client.chat(messages)
        result = self.evaluate(item, response)
        result.response = response
        return result
