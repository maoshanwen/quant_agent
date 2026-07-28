#!/usr/bin/env python3
"""
跳变检测超参数敏感性实验.

使用 continuous_scan 的逐神经元扫描数据，对比不同阈值方法
（IQR / 3σ / MAD）在不同参数下对跳变神经元检测的效果。

评估指标：
  - 检测到的跳变神经元数
  - 跳变严重度分布（mean severity = gradient / threshold）
  - 跨方法一致性（不同方法检测到的神经元重合度）
  - 跨层一致性（同一方法在不同层的检测结果稳定性）

Usage:
  python scripts/exp_jump_threshold_sensitivity.py
"""

import json
import numpy as np
from pathlib import Path
from itertools import combinations

RESULTS_DIR = Path("results/continuous_scan")
OUTPUT_PATH = Path("results/jump_threshold_sensitivity.json")

# 要分析的扫描文件（不同层 × 不同模块）
SCAN_FILES = [
    "L20_q_proj_2bit_500neurons.json",
    "L25_q_proj_2bit_500neurons.json",
]

# 阈值方法配置
THRESHOLD_CONFIGS = {
    "IQR_1.0": ("iqr", 1.0),
    "IQR_1.5": ("iqr", 1.5),
    "IQR_2.0": ("iqr", 2.0),
    "IQR_2.5": ("iqr", 2.5),
    "IQR_3.0": ("iqr", 3.0),
    "3sigma_2": ("3sigma", 2.0),
    "3sigma_3": ("3sigma", 3.0),
    "3sigma_4": ("3sigma", 4.0),
    "MAD_2": ("mad", 2.0),
    "MAD_3": ("mad", 3.0),
    "MAD_4": ("mad", 4.0),
}


def compute_threshold(grads, method, param):
    """根据方法和参数计算阈值."""
    grads = np.array(grads)
    if method == "iqr":
        q75, q25 = np.percentile(grads, [75, 25])
        iqr = q75 - q25
        return q75 + param * iqr
    elif method == "3sigma":
        mean = np.mean(grads)
        std = np.std(grads)
        return mean + param * std
    elif method == "mad":
        med = np.median(grads)
        mad = np.median(np.abs(grads - med))
        return med + param * mad * 1.4826
    else:
        raise ValueError(f"Unknown method: {method}")


def detect_jumps(grads, threshold):
    """检测超过阈值的跳变点，返回索引和严重度."""
    grads = np.array(grads)
    jump_mask = grads > threshold
    jump_indices = np.where(jump_mask)[0]
    severities = grads[jump_mask] / threshold if threshold > 0 else grads[jump_mask]
    return jump_indices, severities


def analyze_scan(scan_data, config_name, method, param):
    """分析单个扫描文件在给定阈值配置下的结果."""
    # 提取梯度（cosine similarity 下降量）
    sims = [p["cosine_similarity"] for p in scan_data["scan"]]
    grads = [sims[i - 1] - sims[i] for i in range(1, len(sims))]

    threshold = compute_threshold(grads, method, param)
    jump_indices, severities = detect_jumps(grads, threshold)

    return {
        "config": config_name,
        "method": method,
        "param": param,
        "threshold": float(threshold),
        "n_total": len(grads),
        "n_jumps": len(jump_indices),
        "jump_ratio": len(jump_indices) / len(grads) if grads else 0,
        "mean_severity": float(np.mean(severities)) if len(severities) > 0 else 0,
        "max_severity": float(np.max(severities)) if len(severities) > 0 else 0,
        "jump_indices": jump_indices.tolist(),
    }


def compute_cross_method_agreement(results_per_config):
    """计算不同方法之间的检测一致性（Jaccard）."""
    configs = list(results_per_config.keys())
    agreement = {}
    for c1, c2 in combinations(configs, 2):
        set1 = set(results_per_config[c1]["jump_indices"])
        set2 = set(results_per_config[c2]["jump_indices"])
        if not set1 and not set2:
            jaccard = 1.0
        elif not set1 or not set2:
            jaccard = 0.0
        else:
            jaccard = len(set1 & set2) / len(set1 | set2)
        agreement[f"{c1}_vs_{c2}"] = round(jaccard, 4)
    return agreement


def main():
    print("=" * 80)
    print("跳变检测超参数敏感性实验")
    print("=" * 80)

    all_results = {"scan_files": {}, "summary": {}}

    for scan_file in SCAN_FILES:
        fpath = RESULTS_DIR / scan_file
        if not fpath.exists():
            print(f"\n[SKIP] {scan_file} not found")
            continue

        with open(fpath) as f:
            scan_data = json.load(f)

        print(f"\n{'='*60}")
        print(f"扫描文件: {scan_file}")
        print(f"神经元数: {len(scan_data['scan'])}")
        print(f"{'='*60}")

        # 梯度分布统计
        sims = [p["cosine_similarity"] for p in scan_data["scan"]]
        grads = np.array([sims[i - 1] - sims[i] for i in range(1, len(sims))])
        print(f"\n梯度分布: mean={np.mean(grads):.8f}, std={np.std(grads):.8f}, "
              f"median={np.median(grads):.8f}")
        print(f"  偏度={float(np.mean(((grads - np.mean(grads)) / (np.std(grads) + 1e-10))**3)):.2f}, "
              f"峰度={float(np.mean(((grads - np.mean(grads)) / (np.std(grads) + 1e-10))**4) - 3):.2f}")

        # 各配置结果
        per_config = {}
        print(f"\n{'配置':<15} {'阈值':>12} {'跳变数':>8} {'比例':>8} {'均严重度':>10} {'最大严重度':>10}")
        print("-" * 75)

        for config_name, (method, param) in THRESHOLD_CONFIGS.items():
            result = analyze_scan(scan_data, config_name, method, param)
            per_config[config_name] = result
            print(f"{config_name:<15} {result['threshold']:>12.8f} {result['n_jumps']:>8} "
                  f"{result['jump_ratio']:>7.1%} {result['mean_severity']:>10.2f} "
                  f"{result['max_severity']:>10.2f}")

        # 跨方法一致性
        agreement = compute_cross_method_agreement(per_config)
        print(f"\n跨方法一致性（Jaccard）:")
        for pair, jaccard in sorted(agreement.items()):
            if "IQR_1.5" in pair:  # 只显示与默认配置的对比
                print(f"  {pair}: {jaccard:.3f}")

        all_results["scan_files"][scan_file] = {
            "n_neurons": len(scan_data["scan"]),
            "grad_stats": {
                "mean": float(np.mean(grads)),
                "std": float(np.std(grads)),
                "median": float(np.median(grads)),
            },
            "configs": {k: {kk: vv for kk, vv in v.items() if kk != "jump_indices"}
                        for k, v in per_config.items()},
            "cross_method_agreement": agreement,
        }

    # 汇总：推荐配置
    print(f"\n{'='*80}")
    print("汇总分析")
    print(f"{'='*80}")

    # 对每个扫描文件，找出IQR_1.5的结果作为基准
    for scan_file, data in all_results["scan_files"].items():
        iqr15 = data["configs"].get("IQR_1.5", {})
        print(f"\n{scan_file}:")
        print(f"  IQR(1.5) 基准: 跳变数={iqr15.get('n_jumps', 'N/A')}, "
              f"阈值={iqr15.get('threshold', 'N/A'):.8f}")
        for config_name, cfg in data["configs"].items():
            if config_name == "IQR_1.5":
                continue
            ratio = cfg["n_jumps"] / iqr15["n_jumps"] if iqr15.get("n_jumps", 0) > 0 else 0
            print(f"  {config_name}: 跳变数={cfg['n_jumps']} ({ratio:.1f}x 基准)")

    # 保存
    with open(OUTPUT_PATH, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
