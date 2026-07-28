"""LLM client — supports both local model (transformers) and API server (OpenAI-compatible)."""

from __future__ import annotations

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _is_awq_model(model_path: str) -> bool:
    """Check if model_path points to an AWQ quantized model."""
    import os, json
    config_path = os.path.join(model_path, "config.json")
    if os.path.isfile(config_path):
        try:
            with open(config_path) as f:
                cfg = json.load(f)
            qcfg = cfg.get("quantization_config", {})
            if qcfg.get("quant_method") == "awq":
                return True
        except Exception:
            pass
    return False


class LocalModelClient:
    """Direct local model inference via transformers — no server needed."""

    def __init__(
        self,
        model_path: str,
        temperature: float = 0,
        max_tokens: int = 4096,
        device: str = "auto",
    ):
        self.model_path = model_path
        self.model = model_path
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._device = device
        self.tokenizer = None
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import os
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading model from %s ...", self.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True,
        )

        # Atomic packed format (WSQ / neuron_adaptive / etc.) can't be loaded by
        # AutoModelForCausalLM — use the project's dequant-on-load loader.
        if os.path.exists(os.path.join(self.model_path, "atomic_packed_manifest.json")):
            import sys
            proj_root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            if proj_root not in sys.path:
                sys.path.insert(0, proj_root)
            from quant_agent.evaluator.model_loader import load_causal_lm_dequantized
            logger.info("Detected atomic packed model — dequantizing to dense for fast generation")
            self._model = load_causal_lm_dequantized(self.model_path, device=self._device)
        elif (os.path.exists(os.path.join(self.model_path, "quant_config.json"))
              or _is_awq_model(self.model_path)):
            # AWQ quantized model — use AutoAWQ for proper loading
            from awq import AutoAWQForCausalLM
            logger.info("Detected AWQ model — loading with AutoAWQ")
            awq_model = AutoAWQForCausalLM.from_quantized(
                self.model_path, fuse_layers=False, trust_remote_code=True)
            self._model = awq_model.model
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map=self._device,
                trust_remote_code=True,
            )
        self._model.eval()
        logger.info("Model loaded: %s", self.model_path)

    @staticmethod
    def _strip_think(text: str) -> str:
        """Remove Qwen3-style <think>...</think> blocks from output."""
        import re
        return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()

    def chat(
        self,
        messages: list[dict],
        json_mode: bool = False,
        stop: Optional[list[str]] = None,
    ) -> str:
        import torch
        self._ensure_loaded()

        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                text = ""
                for m in messages:
                    role, content = m["role"], m["content"]
                    if role == "system":
                        text += f"<|im_start|>system\n{content}<|im_end|>\n"
                    elif role == "user":
                        text += f"<|im_start|>user\n{content}<|im_end|>\n"
                    elif role == "assistant":
                        text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
                text += "<|im_start|>assistant\n"

        inputs = self.tokenizer(text, return_tensors="pt").to(self._model.device)

        gen_kwargs = {
            "max_new_tokens": self.max_tokens,
        }
        if self.temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        if stop:
            from transformers import StoppingCriteria, StoppingCriteriaList

            stop_ids = [self.tokenizer.encode(s, add_special_tokens=False) for s in stop]

            class StopOnTokens(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    for sid in stop_ids:
                        if input_ids[0][-len(sid):].tolist() == sid:
                            return True
                    return False

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopOnTokens()])

        try:
            with torch.no_grad():
                outputs = self._model.generate(**inputs, **gen_kwargs)
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            content = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            return self._strip_think(content)
        except Exception as e:
            logger.error("Local model inference failed: %s", e)
            return ""

    def chat_json(self, messages: list[dict]) -> dict:
        raw = self.chat(messages, json_mode=True)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON response: %s", raw[:200])
            return {}


class LocalLLMClient:
    """Thin wrapper around the OpenAI SDK pointing at a local server."""

    def __init__(
        self,
        api_base: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        temperature: float = 0,
        max_tokens: int = 4096,
    ):
        from openai import OpenAI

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
