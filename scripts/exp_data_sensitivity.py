#!/usr/bin/env python3
"""数据量敏感性实验：不同校准数据量对 QAT 效果的影响。

在 n2 上运行:
    python scripts/exp_data_sensitivity.py --base /home/wangsf/maosw/used/model/Qwen3-14B
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


DATA_AMOUNTS = [500, 1000, 2000, 4000]
BIT_WIDTHS = [2, 3]  # 2-bit 和 3-bit


def run_qat_with_data(base_model: str, output_dir: Path, n_samples: int, bit_width: int):
    """运行指定数据量的 QAT 实验."""
    tag = f"d{bit_width}_n{n_samples}"
    save_path = output_dir / tag
    
    if save_path.exists():
        print(f"[SKIP] {tag} already exists")
        return save_path
    
    print(f"\n{'='*60}")
    print(f"Running QAT: {tag}")
    print(f"{'='*60}")
    
    # 使用 run_wsq_qat.py
    script_dir = Path(__file__).resolve().parent
    cmd = [
        sys.executable, str(script_dir / "run_wsq_qat.py"),
        "--model", str(base_model),
        "--bits", str(bit_width),
        "--rot-vq",
        "--vq-dim", "8",
        "--general-samples", str(n_samples),
        "--epochs", "1.0",
        "--lora-rank", "8",
        "--lora-alpha", "16",
        "--lr", "2e-5",
        "--save-merged", str(save_path),
    ]
    
    print(f"CMD: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    
    if result.returncode != 0:
        print(f"[ERROR] {tag}: {result.stderr[:500]}")
        return None
    
    print(f"[OK] {tag} saved to {save_path}")
    return save_path


def evaluate_model(model_path: Path, bit_width: int, n_samples: int):
    """评估模型的 PPL."""
    script_dir = Path(__file__).resolve().parent
    cmd = [
        sys.executable, str(script_dir / "eval_ppl_only.py"),
        "--model", str(model_path),
        "--output", str(model_path.parent / f"{model_path.name}_ppl.json"),
    ]
    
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
    parser.add_argument("--output", default="results/data_sensitivity", help="Output directory")
    parser.add_argument("--skip-eval", action="store_true", help="Skip PPL evaluation")
    args = parser.parse_args()
    
    base_model = Path(args.base)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    for bit_width in BIT_WIDTHS:
        results[bit_width] = {}
        
        for n_samples in DATA_AMOUNTS:
            tag = f"d{bit_width}_n{n_samples}"
            print(f"\n{'#'*60}")
            print(f"# {tag}")
            print(f"{'#'*60}")
            
            # 运行 QAT
            model_path = run_qat_with_data(base_model, output_dir, n_samples, bit_width)
            
            if model_path is None:
                results[bit_width][n_samples] = {"ppl": None, "status": "failed"}
                continue
            
            # 评估
            if not args.skip_eval:
                ppl = evaluate_model(model_path, bit_width, n_samples)
                results[bit_width][n_samples] = {"ppl": ppl, "status": "ok"}
                print(f"  PPL: {ppl}")
            else:
                results[bit_width][n_samples] = {"ppl": None, "status": "trained"}
    
    # 保存结果
    output_file = output_dir / "data_sensitivity_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Results saved to {output_file}")
    print(f"{'='*60}")
    
    # 打印汇总
    print("\nData Sensitivity Results:")
    print("-" * 50)
    print(f"{'Bit':<5} {'Samples':<10} {'PPL':<15}")
    print("-" * 50)
    for bit_width in BIT_WIDTHS:
        for n_samples in DATA_AMOUNTS:
            ppl = results[bit_width][n_samples].get("ppl")
            ppl_str = f"{ppl:.3f}" if ppl else "N/A"
            print(f"{bit_width:<5} {n_samples:<10} {ppl_str:<15}")


if __name__ == "__main__":
    main()
