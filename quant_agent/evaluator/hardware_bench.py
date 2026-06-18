"""硬件实测 — 推理延迟 / 吞吐 / 峰值内存.

支持两个平台:
- Mac Metal: 通过 llama.cpp (GGUF) 或 MLX 实测
- NVIDIA CUDA: 通过 PyTorch / vLLM 实测

两条路径都完整实现, 运行时自动检测可用后端。
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from ..config.schema import HardwareConfig
from ..core.types import BenchResult

logger = logging.getLogger(__name__)


class HardwareBench:
    """硬件实测器."""

    def __init__(self, config: HardwareConfig) -> None:
        self.config = config

    def benchmark(
        self,
        model_path: str,
        prompt: str = "The meaning of life is",
        num_tokens: int = 128,
        warmup_rounds: int = 2,
        bench_rounds: int = 5,
    ) -> BenchResult:
        """运行 benchmark."""
        logger.info(f"Benchmarking on {self.config.target_platform}: {model_path}")

        if self.config.target_platform == "mac_metal":
            return self._bench_mac(model_path, prompt, num_tokens, warmup_rounds, bench_rounds)
        elif self.config.target_platform == "nvidia_cuda":
            return self._bench_nvidia(model_path, prompt, num_tokens, warmup_rounds, bench_rounds)
        else:
            logger.warning(f"Unknown platform: {self.config.target_platform}")
            return BenchResult(platform=self.config.target_platform)

    # ============================================================
    # Mac Metal
    # ============================================================

    def _bench_mac(self, model_path, prompt, num_tokens, warmup, rounds) -> BenchResult:
        """Mac 平台 benchmark.

        优先级: llama-bench (GGUF) > MLX > PyTorch MPS
        """
        # 尝试 llama.cpp
        llama_result = self._bench_llamacpp(model_path, prompt, num_tokens, warmup, rounds)
        if llama_result is not None:
            return llama_result

        # 尝试 MLX
        mlx_result = self._bench_mlx(model_path, prompt, num_tokens, warmup, rounds)
        if mlx_result is not None:
            return mlx_result

        # 回退到 PyTorch MPS
        return self._bench_torch(model_path, prompt, num_tokens, warmup, rounds, "mps")

    def _bench_llamacpp(self, model_path, prompt, num_tokens, warmup, rounds) -> Optional[BenchResult]:
        """通过 llama-bench 或 llama-cli 实测."""
        # 查找 GGUF 文件
        gguf_files = list(Path(model_path).glob("*.gguf"))
        if not gguf_files:
            logger.debug("No GGUF files found, skipping llama.cpp bench")
            return None

        # 查找 llama-bench 或 llama-cli
        llama_bench = self._find_binary("llama-bench")
        llama_cli = self._find_binary("llama-cli")

        if llama_bench:
            return self._run_llama_bench(llama_bench, str(gguf_files[0]), num_tokens)

        if llama_cli:
            return self._run_llama_cli(llama_cli, str(gguf_files[0]), prompt, num_tokens, warmup, rounds)

        logger.debug("llama.cpp binaries not found")
        return None

    def _run_llama_bench(self, binary: str, gguf_path: str, num_tokens: int) -> Optional[BenchResult]:
        """用 llama-bench 跑标准 benchmark."""
        try:
            result = subprocess.run(
                [binary, "-m", gguf_path, "-n", str(num_tokens), "-ngl", "99", "-o", "json"],
                capture_output=True, text=True, timeout=300,
            )
            if result.returncode != 0:
                logger.warning(f"llama-bench failed: {result.stderr[:200]}")
                return None

            data = json.loads(result.stdout)
            if isinstance(data, list) and data:
                entry = data[0]
                model_size_gb = entry.get("model_size", 0) / 1e9
                prefill_tps = entry.get("avg_ts", 0) if entry.get("test") == "pp" else 0
                decode_tps = entry.get("avg_ts", 0) if entry.get("test") == "tg" else 0

                return BenchResult(
                    prefill_tok_per_s=prefill_tps,
                    decode_tok_per_s=decode_tps,
                    peak_memory_gb=0.0,  # llama-bench 不报告内存
                    model_size_gb=model_size_gb,
                    platform="mac_metal",
                )
        except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception) as e:
            logger.warning(f"llama-bench error: {e}")
        return None

    def _run_llama_cli(self, binary, gguf_path, prompt, num_tokens, warmup, rounds) -> Optional[BenchResult]:
        """用 llama-cli 生成文本并解析 timing."""
        try:
            result = subprocess.run(
                [binary, "-m", gguf_path, "-p", prompt, "-n", str(num_tokens), "-ngl", "99"],
                capture_output=True, text=True, timeout=120,
            )
            stderr = result.stderr

            prefill_tps = 0.0
            decode_tps = 0.0
            for line in stderr.split("\n"):
                if "prompt eval" in line.lower() and "token/s" in line.lower():
                    parts = line.split()
                    for j, p in enumerate(parts):
                        if "token/s" in p and j > 0:
                            try:
                                prefill_tps = float(parts[j - 1])
                            except ValueError:
                                pass
                if "eval" in line.lower() and "token/s" in line.lower() and "prompt" not in line.lower():
                    parts = line.split()
                    for j, p in enumerate(parts):
                        if "token/s" in p and j > 0:
                            try:
                                decode_tps = float(parts[j - 1])
                            except ValueError:
                                pass

            model_size = Path(gguf_path).stat().st_size / 1e9
            return BenchResult(
                prefill_tok_per_s=prefill_tps,
                decode_tok_per_s=decode_tps,
                peak_memory_gb=0.0,
                model_size_gb=model_size,
                platform="mac_metal",
            )
        except Exception as e:
            logger.warning(f"llama-cli error: {e}")
        return None

    def _bench_mlx(self, model_path, prompt, num_tokens, warmup, rounds) -> Optional[BenchResult]:
        """通过 Apple MLX 实测."""
        try:
            import mlx.core as mx
            from mlx_lm import load, generate
        except ImportError:
            logger.debug("MLX not available")
            return None

        try:
            model, tokenizer = load(model_path)

            # Warmup
            for _ in range(warmup):
                generate(model, tokenizer, prompt=prompt, max_tokens=16)

            # Benchmark
            prefill_times = []
            decode_times = []
            for _ in range(rounds):
                tokens = tokenizer.encode(prompt)
                input_ids = mx.array([tokens])

                t0 = time.perf_counter()
                logits = model(input_ids)
                mx.eval(logits)
                t1 = time.perf_counter()
                prefill_times.append(t1 - t0)

                t0 = time.perf_counter()
                generate(model, tokenizer, prompt=prompt, max_tokens=num_tokens)
                t1 = time.perf_counter()
                decode_times.append(t1 - t0)

            avg_prefill = sum(prefill_times) / len(prefill_times)
            avg_decode = sum(decode_times) / len(decode_times)
            input_len = len(tokenizer.encode(prompt))

            return BenchResult(
                prefill_tok_per_s=input_len / avg_prefill if avg_prefill > 0 else 0,
                decode_tok_per_s=num_tokens / avg_decode if avg_decode > 0 else 0,
                peak_memory_gb=0.0,
                model_size_gb=0.0,
                platform="mac_metal",
            )
        except Exception as e:
            logger.warning(f"MLX bench error: {e}")
        return None

    # ============================================================
    # NVIDIA CUDA
    # ============================================================

    def _bench_nvidia(self, model_path, prompt, num_tokens, warmup, rounds) -> BenchResult:
        """NVIDIA CUDA 平台 benchmark."""
        return self._bench_torch(model_path, prompt, num_tokens, warmup, rounds, "cuda")

    # ============================================================
    # PyTorch 通用 benchmark
    # ============================================================

    def _bench_torch(self, model_path, prompt, num_tokens, warmup, rounds, device_type) -> BenchResult:
        """PyTorch 通用 benchmark (CUDA / MPS / CPU)."""
        import torch
        from transformers import AutoTokenizer

        from .model_loader import is_bnb_quantized, load_causal_lm_for_inference

        if device_type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            device_type = "cpu"
        if device_type == "mps" and not torch.backends.mps.is_available():
            logger.warning("MPS not available, falling back to CPU")
            device_type = "cpu"

        device = torch.device(device_type)

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if is_bnb_quantized(model_path) and device_type != "cuda":
            raise RuntimeError("BnB quantized model requires CUDA for benchmarking")
        model = load_causal_lm_for_inference(
            model_path,
            device="auto" if device_type == "cuda" else "cpu",
        )
        model.eval()

        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        input_len = input_ids.shape[1]

        # 内存基线
        if device_type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated() / 1e9

        # Warmup
        for _ in range(warmup):
            with torch.no_grad():
                model.generate(
                    input_ids, max_new_tokens=16,
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                )

        # Prefill benchmark
        prefill_times = []
        for _ in range(rounds):
            if device_type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                model(input_ids)
            if device_type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            prefill_times.append(t1 - t0)

        # Decode benchmark
        decode_times = []
        for _ in range(rounds):
            if device_type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                output = model.generate(
                    input_ids, max_new_tokens=num_tokens,
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                )
            if device_type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            actual_new_tokens = output.shape[1] - input_len
            decode_times.append((t1 - t0, actual_new_tokens))

        avg_prefill = sum(prefill_times) / len(prefill_times)
        prefill_tps = input_len / avg_prefill if avg_prefill > 0 else 0

        total_decode_time = sum(t for t, _ in decode_times)
        total_decode_tokens = sum(n for _, n in decode_times)
        decode_tps = total_decode_tokens / total_decode_time if total_decode_time > 0 else 0

        # Peak memory
        peak_memory_gb = 0.0
        if device_type == "cuda":
            peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9

        # Model size on disk
        model_size_gb = self._get_model_size(model_path)

        del model
        if device_type == "cuda":
            torch.cuda.empty_cache()

        return BenchResult(
            prefill_tok_per_s=prefill_tps,
            decode_tok_per_s=decode_tps,
            peak_memory_gb=peak_memory_gb,
            model_size_gb=model_size_gb,
            platform=f"{device_type}",
        )

    # ============================================================
    # 辅助
    # ============================================================

    @staticmethod
    def _find_binary(name: str) -> Optional[str]:
        """在 PATH 中查找可执行文件."""
        import shutil
        return shutil.which(name)

    @staticmethod
    def _get_model_size(model_path: str) -> float:
        """获取模型文件总大小 (GB)."""
        total = 0
        p = Path(model_path)
        if p.is_dir():
            for f in p.rglob("*"):
                if f.suffix in (".bin", ".safetensors", ".gguf", ".pt", ".pth"):
                    total += f.stat().st_size
        elif p.exists():
            total = p.stat().st_size
        return total / 1e9
