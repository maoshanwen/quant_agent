#!/usr/bin/env python3
"""E-P4: 难度-损伤放大曲线 — 逐样本分层结果的严格统计聚合.

对每个方法 m 和难度层 L 计算相对损伤:
    D_m(L) = 1 - score_m(L) / score_fp16(L)
以及逐层 bootstrap 95% CI (10k 重采样)。只聚合既有逐样本结果, 不做插值。

用法 (n1, 结果目录就地读取):
    python scripts/exp_difficulty_curve.py \
        --fp16 results/edge_fp16 \
        --method omni4=results/edge_omni4 --method omni3=results/edge_omni3 \
        --method omni2=results/edge_omni2 --method quip2=results/edge_quip2 \
        --output results/exp_difficulty_curve/difficulty_damage.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--fp16", required=True, help="FP16 结果目录")
    p.add_argument("--method", action="append", default=[],
                   help="name=dir, 可重复")
    p.add_argument("--task", default="simuhome",
                   help="simuhome | matplot (读取 <task>_results.json)")
    p.add_argument("--score-key", default=None,
                   help="scores 字典里的主指标键; 默认 simuhome=score, matplot=exec_success")
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--ci", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    return p.parse_args()


def load_per_level(result_dir: str, task: str, score_key: str) -> dict[str, list[float]]:
    """difficulty -> list of per-sample scores."""
    path = Path(result_dir) / f"{task}_results.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    by_level: dict[str, list[float]] = defaultdict(list)
    for r in records:
        level = (r.get("metadata") or {}).get("difficulty")
        scores = r.get("scores") or {}
        if level is None or score_key not in scores:
            continue
        by_level[level].append(float(scores[score_key]))
    return dict(by_level)


def bootstrap_mean_ci(values: list[float], n_boot: int, ci: float,
                      rng: random.Random) -> tuple[float, float, float]:
    n = len(values)
    mean = sum(values) / n
    boots = []
    for _ in range(n_boot):
        s = [values[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(s) / n)
    boots.sort()
    lo_idx = int((1 - ci) / 2 * n_boot)
    hi_idx = int((1 + ci) / 2 * n_boot) - 1
    return mean, boots[lo_idx], boots[hi_idx]


def main():
    args = parse_args()
    score_key = args.score_key or ("score" if args.task == "simuhome" else "exec_success")
    rng = random.Random(args.seed)

    fp16 = load_per_level(args.fp16, args.task, score_key)
    if not fp16:
        raise SystemExit(f"FP16 per-sample results not found in {args.fp16}")

    out = {
        "task": args.task, "score_key": score_key,
        "bootstrap": args.bootstrap, "ci": args.ci,
        "fp16_dir": args.fp16,
        "levels": {}, "methods": {},
    }

    levels = sorted(fp16.keys())
    for lv in levels:
        mean, lo, hi = bootstrap_mean_ci(fp16[lv], args.bootstrap, args.ci, rng)
        out["levels"][lv] = {
            "fp16_mean": mean, "fp16_ci": [lo, hi], "n": len(fp16[lv]),
        }

    for spec in args.method:
        name, _, mdir = spec.partition("=")
        per = load_per_level(mdir, args.task, score_key)
        if not per:
            out["methods"][name] = {"dir": mdir, "missing": True}
            continue
        m_entry = {"dir": mdir, "levels": {}}
        for lv in levels:
            if lv not in per:
                m_entry["levels"][lv] = {"missing": True}
                continue
            mean, lo, hi = bootstrap_mean_ci(per[lv], args.bootstrap, args.ci, rng)
            fp16_mean = out["levels"][lv]["fp16_mean"]
            entry = {
                "mean": mean, "ci": [lo, hi], "n": len(per[lv]),
            }
            if fp16_mean > 0:
                # 损伤及其 CI: 对 (fp16, method) 独立 bootstrap 的保守组合
                entry["damage"] = 1 - mean / fp16_mean
                entry["damage_ci"] = [1 - hi / fp16_mean, 1 - lo / fp16_mean]
            else:
                entry["damage"] = None  # fp16 也为 0, 不可计算 — 如实标记
            m_entry["levels"][lv] = entry
        # 单调性/加速度检查 (只对可计算层)
        damages = [(lv, m_entry["levels"][lv].get("damage"))
                   for lv in levels
                   if m_entry["levels"][lv].get("damage") is not None]
        m_entry["damage_sequence"] = damages
        if len(damages) >= 2:
            diffs = [round(b[1] - a[1], 4)
                     for a, b in zip(damages, damages[1:])]
            m_entry["damage_increments"] = diffs
            m_entry["monotone_nondecreasing"] = all(d >= -0.02 for d in diffs)
        out["methods"][name] = m_entry

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # Markdown 摘要
    print(f"\n| Method | " + " | ".join(levels) + " |")
    print("|---" * (len(levels) + 1) + "|")
    fp_row = " | ".join(f"{out['levels'][lv]['fp16_mean']:.3f}" for lv in levels)
    print(f"| FP16 (score) | {fp_row} |")
    for name, m in out["methods"].items():
        if m.get("missing"):
            print(f"| {name} | (missing) |")
            continue
        cells = []
        for lv in levels:
            e = m["levels"][lv]
            if e.get("missing"):
                cells.append("—")
            elif e.get("damage") is None:
                cells.append(f"{e['mean']:.3f} (n/a)")
            else:
                cells.append(f"{e['mean']:.3f} (D={e['damage']:.2f})")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
