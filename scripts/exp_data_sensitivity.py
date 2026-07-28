#!/usr/bin/env python3
"""数据量敏感性实验：不同校准数据量对 QAT 效果的影响。

在 ks 上运行:
    PYTHONPATH=/home/wangsf/quant_agent /home/wangsf/.conda/envs/bl_wsq/bin/python \
      scripts/exp_data_sensitivity.py --base /home/wangsf/maosw/used/model/qwen3_14B
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


DATA_AMOUNTS = [500, 1000, 2000, 4000]
BIT_WIDTHS = [2, 3]  # 2-bit 和 3-bit


def run_qat_with_data(base_model: str, output_dir: Path, n_samples: int, bit_width: int):
    """运行指定数据量的 QAT 实验, 返回 (ppl_pre_qat, ppl_post_qat) 或 None."""
    # 2-bit 用 d=8, 3-bit 用 d=5 (K=32768, 兼顾精度与工程可行性)
    vq_dim = 8 if bit_width == 2 else 5
    tag = f"d{bit_width}_n{n_samples}"
    result_file = output_dir / f"{tag}_result.json"
    
    if result_file.exists():
        print(f"[SKIP] {tag} already done")
        with open(result_file) as f:
            return json.load(f)
    
    print(f"\n{'='*60}")
    print(f"Running QAT: {tag} (vq_dim={vq_dim})")
    print(f"{'='*60}")
    
    # 使用 run_wsq_qat.py (--result-file 保存 ppl_pre/post_qat, 不 save-merged)
    script_dir = Path(__file__).resolve().parent
    # 确保使用当前 conda 环境的 python (而非可能指向 base 的 sys.executable)
    python_exe = os.path.realpath(sys.executable)
    cmd = [
        python_exe, str(script_dir / "run_wsq_qat.py"),
        "--model", str(base_model),
        "--bits", str(bit_width),
        "--rot-vq",
        "--vq-dim", str(vq_dim),
        "--general-samples", str(n_samples),
        "--epochs", "1.0",
        "--lora-rank", "8",
        "--lora-alpha", "16",
        "--lr", "2e-5",
        "--result-file", str(result_file),
    ]
    
    print(f"CMD: {' '.join(cmd)}")
    # 设置 PYTHONPATH 确保子进程能 import quant_agent
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    try:
        result = subprocess.run(cmd, timeout=14400, env=env)  # 4h 超时
    except subprocess.TimeoutExpired:
        print(f"[ERROR] {tag} timed out (4h)")
        return None
    
    if result.returncode != 0:
        print(f"[ERROR] {tag} failed (exit={result.returncode})")
        return None
    
    if result_file.exists():
        with open(result_file) as f:
            data = json.load(f)
        print(f"[OK] {tag}: pre={data.get('ppl_pre_qat')}, post={data.get('ppl_post_qat')}")
        return data
    
    print(f"[WARN] {tag}: result file not found")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Base model path")
    parser.add_argument("--output", default="results/data_sensitivity", help="Output directory")
    parser.add_argument("--data-amounts", type=int, nargs="+", default=DATA_AMOUNTS,
                        help=f"Data amounts to run (default: {DATA_AMOUNTS})")
    parser.add_argument("--bit-widths", type=int, nargs="+", default=BIT_WIDTHS,
                        help=f"Bit widths to run (default: {BIT_WIDTHS})")
    parser.add_argument("--gpu", type=int, default=None,
                        help="CUDA_VISIBLE_DEVICES (e.g. 0 or 1)")
    parser.add_argument("--no-summary", action="store_true",
                        help="Skip final summary file (for parallel runs)")
    args = parser.parse_args()
    
    # 设置 GPU
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        print(f"[GPU] CUDA_VISIBLE_DEVICES={args.gpu}")
    
    base_model = Path(args.base)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    for bit_width in args.bit_widths:
        results[bit_width] = {}
        
        for n_samples in args.data_amounts:
            tag = f"d{bit_width}_n{n_samples}"
            print(f"\n{'#'*60}")
            print(f"# {tag}")
            print(f"{'#'*60}")
            
            # 运行 QAT (训练 + 忠实评测, ppl_post_qat 直接由 run_wsq_qat.py 输出)
            data = run_qat_with_data(base_model, output_dir, n_samples, bit_width)
            
            if data is None:
                results[bit_width][n_samples] = {"ppl": None, "status": "failed"}
                continue
            
            ppl = data.get("ppl_post_qat")
            results[bit_width][n_samples] = {
                "ppl_pre_qat": data.get("ppl_pre_qat"),
                "ppl_post_qat": ppl,
                "status": "ok",
            }
            print(f"  PPL (post-QAT): {ppl}")
    
    # 保存汇总结果 (并行模式跳过)
    if not args.no_summary:
        output_file = output_dir / "data_sensitivity_results.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n{'='*60}")
        print(f"Results saved to {output_file}")
        print(f"{'='*60}")
    
    # 打印汇总表
    print("\nData Sensitivity Results:")
    print("-" * 55)
    print(f"{'Bit':<5} {'Samples':<10} {'PPL':<15}")
    print("-" * 55)
    for bit_width in args.bit_widths:
        for n_samples in args.data_amounts:
            ppl = results[bit_width][n_samples].get("ppl_post_qat")
            ppl_str = f"{ppl:.3f}" if ppl else "N/A"
            print(f"{bit_width:<5} {n_samples:<10} {ppl_str:<15}")


if __name__ == "__main__":
    main()
