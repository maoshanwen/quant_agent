"""量化执行引擎 — 调用后端完成实际量化.

支持的量化方法 (对应 ARCHITECTURE §8.2):
- gptq:        auto-gptq, 基于 Hessian 的权重量化
- awq:         autoawq, 激活感知权重量化
- rtn:         Round-to-Nearest, 最快但精度低
- smoothquant: 激活平滑 + 权重量化联合
- bnb_nf4:     bitsandbytes NormalFloat4, 适合 QLoRA
- gguf:        llama.cpp GGUF 格式导出
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Optional

from ..core.types import QuantPlan, LayerQuantSpec

logger = logging.getLogger(__name__)


class QuantEngine:
    """量化后端调度器."""

    def quantize(
        self,
        model_path: str,
        plan: QuantPlan,
        calib_data_dir: str,
    ) -> str:
        """执行量化, 按 plan 中每层的 method 分发."""
        methods = set(s.method for s in plan.layers if s.method != "skip")
        logger.info(f"Quantizing {model_path} with methods: {methods}")

        output_dir = str(
            Path(model_path).parent / f"{Path(model_path).name}_quant_{plan.plan_id}"
        )
        os.makedirs(output_dir, exist_ok=True)

        for method in methods:
            layers = [s for s in plan.layers if s.method == method]
            dispatch = {
                "gptq": self._run_gptq,
                "awq": self._run_awq,
                "rtn": self._run_rtn,
                "smoothquant": self._run_smoothquant,
                "bnb_nf4": self._run_bnb_nf4,
                "gguf": self._run_gguf,
            }
            handler = dispatch.get(method)
            if handler is None:
                logger.warning(f"Unknown method: {method}, skipping.")
                continue
            handler(model_path, layers, calib_data_dir, output_dir)

        return output_dir

    # ============================================================
    # GPTQ — auto-gptq
    # ============================================================

    def _run_gptq(self, model_path, layers, calib_dir, output_dir):
        """GPTQ: 基于 Hessian 逆的逐层权重量化.

        特点: 精度最高, 但需要校准数据计算 Hessian, 量化较慢。
        包: auto-gptq (pip install auto-gptq)
        """
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        from transformers import AutoTokenizer

        bits = layers[0].weight_bits if layers else 4
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        calib_data = self._load_calib_texts(calib_dir, tokenizer, max_samples=128)

        quantize_config = BaseQuantizeConfig(
            bits=bits,
            group_size=128,
            desc_act=True,
            damp_percent=0.01,
        )

        model = AutoGPTQForCausalLM.from_pretrained(
            model_path, quantize_config, trust_remote_code=True,
        )
        model.quantize(calib_data)
        model.save_quantized(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"GPTQ {bits}-bit done → {output_dir}")

    # ============================================================
    # AWQ — autoawq
    # ============================================================

    def _run_awq(self, model_path, layers, calib_dir, output_dir):
        """AWQ: 激活感知权重量化, 保护 salient weight channels.

        特点: 比 GPTQ 快, 精度接近, 特别适合 4-bit。
        包: autoawq (pip install autoawq)
        """
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer

        bits = layers[0].weight_bits if layers else 4
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        model = AutoAWQForCausalLM.from_pretrained(model_path, trust_remote_code=True)
        quant_config = {
            "zero_point": True,
            "q_group_size": 128,
            "w_bit": bits,
            "version": "GEMM",
        }
        model.quantize(tokenizer, quant_config=quant_config)
        model.save_quantized(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"AWQ {bits}-bit done → {output_dir}")

    # ============================================================
    # RTN — Round-to-Nearest
    # ============================================================

    def _run_rtn(self, model_path, layers, calib_dir, output_dir):
        """RTN: 最简单的权重量化, 直接 round 到最近的量化值.

        特点: 无需校准数据, 最快, 但精度最低。
        用 transformers 内置的 BitsAndBytesConfig 或手动实现。
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bits = layers[0].weight_bits if layers else 4
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        if bits == 4:
            bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4")
        elif bits == 8:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        else:
            bnb_config = None

        model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=bnb_config, trust_remote_code=True,
        )
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"RTN {bits}-bit done → {output_dir}")

    # ============================================================
    # SmoothQuant — 激活平滑 + 权重量化
    # ============================================================

    def _run_smoothquant(self, model_path, layers, calib_dir, output_dir):
        """SmoothQuant: 将激活的 outlier 转移到权重上, 再做 W8A8.

        特点: 适合 W8A8 部署, 在激活有 outlier 时比纯权重量化好。
        核心: 对每层计算 smoothing factor s, 使
              Y = (Xdiag(s)^-1) @ (diag(s)W) 激活和权重都更易量化。
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, trust_remote_code=True,
        )
        calib_data = self._load_calib_texts(calib_dir, tokenizer, max_samples=64)

        # 采集激活统计
        act_scales = self._collect_activation_scales(model, tokenizer, calib_data)

        # 对每个 Linear 层做 smooth
        alpha = 0.5  # smoothing 强度, 0.5 是经典值
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if name not in act_scales:
                continue
            scale = act_scales[name]
            w_scale = module.weight.abs().max(dim=0).values
            smooth = (scale.pow(alpha) / w_scale.pow(1 - alpha)).clamp(min=1e-5)
            module.weight.data = module.weight.data * smooth.unsqueeze(0)

        # smooth 后做 RTN 8-bit 量化
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                w = module.weight.data
                scale = w.abs().max() / 127
                module.weight.data = torch.round(w / scale).clamp(-128, 127) * scale

        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"SmoothQuant W8A8 done → {output_dir}")

    def _collect_activation_scales(self, model, tokenizer, calib_data) -> dict:
        """采集每层输入激活的 per-channel abs max."""
        import torch

        scales = {}
        hooks = []

        def _make_hook(name):
            def hook_fn(module, input, output):
                x = input[0] if isinstance(input, tuple) else input
                abs_max = x.abs().amax(dim=list(range(x.dim() - 1)))
                if name in scales:
                    scales[name] = torch.max(scales[name], abs_max)
                else:
                    scales[name] = abs_max
            return hook_fn

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                hooks.append(module.register_forward_hook(_make_hook(name)))

        model.eval()
        with torch.no_grad():
            for sample in calib_data[:32]:
                ids = sample["input_ids"].unsqueeze(0).to(next(model.parameters()).device)
                model(ids)

        for h in hooks:
            h.remove()
        return scales

    # ============================================================
    # BnB NF4 — bitsandbytes NormalFloat4
    # ============================================================

    def _run_bnb_nf4(self, model_path, layers, calib_dir, output_dir):
        """bitsandbytes NF4: 信息论最优的 4-bit 数据类型.

        特点: 专为正态分布权重设计, QLoRA 标配, 无需校准数据。
        包: bitsandbytes (pip install bitsandbytes)
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=bnb_config, trust_remote_code=True,
        )
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"BnB NF4 done → {output_dir}")

    # ============================================================
    # GGUF — llama.cpp 格式导出
    # ============================================================

    def _run_gguf(self, model_path, layers, calib_dir, output_dir):
        """GGUF: 转换为 llama.cpp 格式, 支持多种量化类型.

        特点: 端侧部署标配 (Mac Metal / CPU), 支持 Q2_K ~ Q8_0。
        工具: llama.cpp 的 convert_hf_to_gguf.py + llama-quantize。
        """
        bits = layers[0].weight_bits if layers else 4
        # bits → GGUF 量化类型映射
        gguf_type_map = {
            2: "q2_k", 3: "q3_k_m", 4: "q4_k_m",
            5: "q5_k_m", 6: "q6_k", 8: "q8_0", 16: "f16",
        }
        quant_type = gguf_type_map.get(bits, "q4_k_m")

        # Step 1: HF → GGUF FP16
        fp16_gguf = Path(output_dir) / "model-fp16.gguf"
        convert_script = self._find_convert_script()
        if convert_script is None:
            raise FileNotFoundError(
                "llama.cpp convert_hf_to_gguf.py not found. "
                "Install: git clone https://github.com/ggerganov/llama.cpp"
            )

        subprocess.run(
            ["python", convert_script, model_path, "--outfile", str(fp16_gguf), "--outtype", "f16"],
            check=True,
        )

        # Step 2: 量化
        if quant_type == "f16":
            logger.info(f"GGUF F16 (no quantization) → {fp16_gguf}")
            return

        quantize_bin = self._find_binary("llama-quantize")
        if quantize_bin is None:
            raise FileNotFoundError("llama-quantize not found in PATH")

        output_gguf = Path(output_dir) / f"model-{quant_type}.gguf"
        subprocess.run(
            [quantize_bin, str(fp16_gguf), str(output_gguf), quant_type.upper()],
            check=True,
        )

        fp16_gguf.unlink(missing_ok=True)
        logger.info(f"GGUF {quant_type} done → {output_gguf}")

    # ============================================================
    # 辅助函数
    # ============================================================

    def _load_calib_texts(self, calib_dir, tokenizer, max_samples=128) -> list:
        """加载校准数据并 tokenize."""
        calib_path = Path(calib_dir)
        texts = []

        for jsonl in calib_path.glob("*.jsonl"):
            with open(jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        texts.append(obj.get("text", ""))
                        if len(texts) >= max_samples:
                            break
            if len(texts) >= max_samples:
                break

        return [tokenizer(t, return_tensors="pt", truncation=True, max_length=2048) for t in texts]

    @staticmethod
    def _find_convert_script() -> Optional[str]:
        """查找 llama.cpp 的 convert_hf_to_gguf.py."""
        import shutil
        candidates = [
            Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
            Path("/usr/local/share/llama.cpp/convert_hf_to_gguf.py"),
            Path("./llama.cpp/convert_hf_to_gguf.py"),
        ]
        for p in candidates:
            if p.exists():
                return str(p)
        which = shutil.which("convert_hf_to_gguf.py")
        return which

    @staticmethod
    def _find_binary(name: str) -> Optional[str]:
        import shutil
        return shutil.which(name)
