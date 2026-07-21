#!/usr/bin/env python3
"""Re-quantize vs Keep FP16 Adapter 对比实验。

对比三种策略:
A. Merge LoRA → Re-quantize → 真 N-bit (已实现)
B. Quantized base + FP16 LoRA adapter directly (不合并)
C. Merge LoRA → No re-quantize → FP16 (upper bound)

在 n2 上运行:
    python scripts/exp_requant_vs_adapter.py --base /data/models/Qwen/Qwen3-14B
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_method_a(base_model: str, output_dir: Path):
    """Method A: Merge LoRA → Re-quantize → 真 N-bit."""
    tag = "method_a_requant"
    save_path = output_dir / tag
    
    if save_path.exists():
        print(f"[SKIP] {tag} already exists")
        return save_path
    
    print(f"\n{'='*60}")
    print(f"Method A: Merge + Re-quantize")
    print(f"{'='*60}")
    
    cmd = [
        sys.executable, "-m", "quant_agent.executor.trainer",
        "--base-model", str(base_model),
        "--scheme", "wsq2",
        "--rot",
        "--vq", "--vq-dim", "8",
        "--qat",
        "--qat-lora-rank", "8",
        "--qat-train-samples", "1000",
        "--qat-max-steps", "200",
        "--qat-lr", "5e-5",
        "--save-merged", str(save_path),
        "--skip-eval",
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] {tag}: {result.stderr[:500]}")
        return None
    
    return save_path


def run_method_b(base_model: str, output_dir: Path):
    """Method B: Quantized base + FP16 LoRA adapter (不合并)."""
    tag = "method_b_adapter"
    save_path = output_dir / tag
    
    if save_path.exists():
        print(f"[SKIP] {tag} already exists")
        return save_path
    
    print(f"\n{'='*60}")
    print(f"Method B: Quantized base + FP16 adapter")
    print(f"{'='*60}")
    
    # 先量化基座（不做 QAT）
    quant_base = output_dir / "quant_base_no_qat"
    if not quant_base.exists():
        cmd_quant = [
            sys.executable, "scripts/make_wsq_rot_vq_fakequant.py",
            "--model", str(base_model),
            "--bits", "2",
            "--rot", "--vq", "--vq-dim", "8",
            "--output", str(quant_base),
        ]
        result = subprocess.run(cmd_quant, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[ERROR] quant base: {result.stderr[:500]}")
            return None
    
    # 训练 LoRA adapter（不合并）
    cmd = [
        sys.executable, "-m", "quant_agent.executor.trainer",
        "--base-model", str(quant_base),
        "--qat",  # 只训练 LoRA
        "--qat-lora-rank", "8",
        "--qat-train-samples", "1000",
        "--qat-max-steps", "200",
        "--qat-lr", "5e-5",
        "--save-lora-only", str(save_path),  # 只保存 LoRA
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[ERROR] {tag}: {result.stderr[:500]}")
        return None
    
    return save_path


def evaluate_model(model_path: Path, adapter_path: Path = None):
    """评估模型 PPL."""
    script_dir = Path(__file__).resolve().parent
    cmd = [
        sys.executable, str(script_dir / "eval_ppl_only.py"),
        "--model", str(model_path),
        "--output", str(model_path.parent / f"{model_path.name}_ppl.json"),
    ]
    
    if adapter_path:
        # eval_ppl_only.py 不支持 adapter，需要合并后评测
        print(f"  [WARN] Adapter mode not supported directly, skipping adapter eval")
        return None
    
    print(f"  Evaluating {model_path.name}...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    
    if result.returncode != 0:
        print(f"  [EVAL ERROR] {result.stderr[:300]}")
        return None
    
    # 从输出 JSON 读取 PPL
    ppl_json = model_path.parent / f"{model_path.name}_ppl.json"
    if ppl_json.exists():
        with open(ppl_json) as f:
            data = json.load(f)
        for model_name, model_data in data.items():
            if "perplexity" in model_data:
                return model_data["perplexity"]
    
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Base model path")
    parser.add_argument("--output", default="results/requant_vs_adapter", help="Output directory")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    
    base_model = Path(args.base)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Method A: Merge + Re-quantize
    path_a = run_method_a(base_model, output_dir)
    if path_a and not args.skip_eval:
        ppl_a = evaluate_model(path_a)
        results["A_requant"] = {"ppl": ppl_a, "desc": "Merge LoRA → Re-quantize → 真 N-bit"}
        print(f"  Method A PPL: {ppl_a}")
    
    # Method B: Quantized base + FP16 adapter
    path_b = run_method_b(base_model, output_dir)
    if path_b and not args.skip_eval:
        ppl_b = evaluate_model(output_dir / "quant_base_no_qat", path_b)
        results["B_adapter"] = {"ppl": ppl_b, "desc": "Quantized base + FP16 LoRA adapter"}
        print(f"  Method B PPL: {ppl_b}")
    
    # Method C: FP16 upper bound (merge without re-quantize)
    # 这个可以直接用 QAT 训练后的 merged FP16 模型
    if path_a and not args.skip_eval:
        # 假设 Method A 的 save_path 有 merged FP16 版本
        fp16_merged = path_a.parent / "method_c_fp16_merged"
        if not fp16_merged.exists():
            print(f"\n  [INFO] Method C (FP16 merged) not available, using baseline")
            results["C_fp16"] = {"ppl": None, "desc": "Merge LoRA → FP16 (upper bound, need separate run)"}
        else:
            ppl_c = evaluate_model(fp16_merged)
            results["C_fp16"] = {"ppl": ppl_c, "desc": "Merge LoRA → FP16"}
            print(f"  Method C PPL: {ppl_c}")
    
    # 保存结果
    output_file = output_dir / "requant_vs_adapter_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Results saved to {output_file}")
    print(f"{'='*60}")
    
    # 打印汇总
    print("\nRe-quantize vs Adapter Comparison:")
    print("-" * 70)
    print(f"{'Method':<20} {'PPL':<15} {'Description'}")
    print("-" * 70)
    for method, data in results.items():
        ppl_str = f"{data['ppl']:.3f}" if data.get('ppl') else "N/A"
        print(f"{method:<20} {ppl_str:<15} {data['desc']}")


if __name__ == "__main__":
    main()
