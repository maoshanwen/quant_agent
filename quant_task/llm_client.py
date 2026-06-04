"""Local LLM client — OpenAI-compatible API, no API key required."""

from __future__ import annotations

import json
import logging
from typing import Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


class LocalLLMClient:
    """Thin wrapper around the OpenAI SDK pointing at a local server."""

    def __init__(
        self,
        api_base: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        temperature: float = 0,
        max_tokens: int = 4096,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(api_key="EMPTY", base_url=api_base)

    def chat(
        self,
        messages: list[dict],
        json_mode: bool = False,
        stop: Optional[list[str]] = None,
    ) -> str:
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if stop:
            kwargs["stop"] = stop

        try:
            resp = self._client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            return content.strip()
        except Exception as e:
            logger.error("LLM request failed: %s", e)
            return ""

    def chat_json(self, messages: list[dict]) -> dict:
        raw = self.chat(messages, json_mode=True)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON response: %s", raw[:200])
            return {}
