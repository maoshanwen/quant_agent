"""Minimal DeepSeek client (OpenAI-compatible) for data construction.

Key is read from $DEEPSEEK_API_KEY or a gitignored key file (default: .deepseek_key
at repo root). Never hardcode the key in committed scripts.
"""
from __future__ import annotations

import os
import time
from pathlib import Path


def load_key(key_file: str | None = None) -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    candidates = [key_file] if key_file else []
    candidates += [
        str(Path(__file__).resolve().parent.parent / ".deepseek_key"),
        os.path.expanduser("~/.deepseek_key"),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return open(c).read().strip()
    raise RuntimeError(
        "DeepSeek key not found. Set $DEEPSEEK_API_KEY or create .deepseek_key at repo root."
    )


class DeepSeekClient:
    """OpenAI-compatible chat client over plain HTTP (no openai SDK dependency)."""

    def __init__(
        self,
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com/v1",
        key_file: str | None = None,
        max_tokens: int = 4096,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = load_key(key_file)

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int | None = None,
        retries: int = 4,
    ) -> str:
        import requests

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.key}",
        }
        last_err = None
        for i in range(retries):
            try:
                resp = requests.post(self.url, json=payload, headers=headers, timeout=180)
                resp.raise_for_status()
                data = resp.json()
                return (data["choices"][0]["message"]["content"] or "").strip()
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(2 * (i + 1))
        raise RuntimeError(f"DeepSeek request failed after {retries} retries: {last_err}")
