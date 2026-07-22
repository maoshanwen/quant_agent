#!/usr/bin/env python3
"""选取论文附录用的优势样本 — 每个任务选一个我们方法表现最好的样本，
然后展示同任务不同量化方法的回答对比。同时复制 MatPlot 可视化图。"""

import json
import os
import shutil
from pathlib import Path
from collections import defaultdict

BASE = Path(__file__).resolve().parent.parent / "results" / "edge_2bit_samples"
OUTPUT = Path(__file__).resolve().parent.parent / "results" / "appendix_samples"
MODELS = ["fp16", "omniquant_2bit", "quip_2bit", "wsq2_pure", "fullstack_2bit_d8"]
MODEL_LABELS = {
    "fp16": "FP16",
    "omniquant_2bit": "OmniQuant @2",
    "quip_2bit": "QuIP# @2",
    "wsq2_pure": "WSQ @2 (pure)",
    "fullstack_2bit_d8": "Ours @2 (d=8)",
}

TASKS = ["matplot", "chinatravel", "simuhome"]
MAIN_METRIC = {
    "matplot": "exec_success",
    "chinatravel": "parseable",
    "simuhome": "score",
}


def load_results(model, task):
    path = BASE / model / f"{task}_results.json"
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def select_best_samples():
    """对每个任务，找我们方法(fullstack)表现最好的样本ID。
    matplot: 我们方法全0分，选 FP16&QuIP# 都成功的 #1（L1），展示图对比。
    """
    best = {}
    best["matplot"] = "1"
    print(f"[matplot] best sample: 1 (FP16 & QuIP# exec_success=1, 2-bit methods fail)")
    for task in ["chinatravel", "simuhome"]:
        ours = load_results("fullstack_2bit_d8", task)
        if not ours:
            continue
        metric = MAIN_METRIC[task]
        scored = [(r["scores"].get(metric, 0), r["task_id"]) for r in ours]
        scored.sort(reverse=True)
        best[task] = scored[0][1] if scored else None
        print(f"[{task}] best sample for Ours: {best[task]} "
              f"(score={scored[0][0]:.2f})")
    return best


def collect_comparison(best_ids):
    """对每个任务的最佳样本，收集所有模型的回答。"""
    comparisons = {}
    for task, tid in best_ids.items():
        if not tid:
            continue
        comparisons[task] = {"task_id": tid, "models": {}}
        for model in MODELS:
            results = load_results(model, task)
            for r in results:
                if str(r["task_id"]) == str(tid):
                    comparisons[task]["models"][model] = {
                        "label": MODEL_LABELS[model],
                        "scores": r["scores"],
                        "response": r.get("response", ""),
                        "metadata": r.get("metadata", {}),
                    }
                    break
    return comparisons


def copy_matplot_figures(best_ids):
    """复制 MatPlot 任务的 output.png / stderr.txt / code.py 到附录目录。"""
    fig_dir = OUTPUT / "matplot_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tid = best_ids.get("matplot")
    if not tid:
        return
    for model in MODELS:
        src_dir = BASE / model / "matplot_workspace" / f"example_{tid}"
        if not src_dir.exists():
            print(f"  [WARN] No workspace for {model} example_{tid}")
            continue
        # 复制 output.png（成功时才有）
        src_png = src_dir / "output.png"
        if src_png.exists():
            dst = fig_dir / f"{model}_example_{tid}.png"
            shutil.copy2(src_png, dst)
            print(f"  Copied {model} fig -> {dst.name}")
        else:
            print(f"  [NO FIG] {model} example_{tid} (exec failed)")
        # 复制 stderr.txt（失败时才有）
        src_err = src_dir / "stderr.txt"
        if src_err.exists():
            dst = fig_dir / f"{model}_example_{tid}_stderr.txt"
            shutil.copy2(src_err, dst)
            print(f"  Copied {model} stderr -> {dst.name}")
        # 复制 ground_truth
        src_gt = src_dir / "ground_truth.png"
        if src_gt.exists() and model == MODELS[0]:
            dst = fig_dir / f"ground_truth_example_{tid}.png"
            shutil.copy2(src_gt, dst)
            print(f"  Copied ground_truth -> {dst.name}")


def truncate_response(text, max_len=800):
    if len(text) <= max_len:
        return text
    return text[:max_len] + "\n... (truncated)"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Selecting best samples for appendix")
    print("=" * 60)

    best_ids = select_best_samples()
    comparisons = collect_comparison(best_ids)

    # 保存完整对比 JSON
    with open(OUTPUT / "comparisons.json", "w", encoding="utf-8") as f:
        json.dump(comparisons, f, ensure_ascii=False, indent=2)

    # 生成 Markdown 对比文档
    md_lines = ["# 附录样本对比（2-bit 量化方法在同一任务上的回答）\n"]

    for task in TASKS:
        if task not in comparisons:
            continue
        comp = comparisons[task]
        tid = comp["task_id"]
        md_lines.append(f"\n## {task.upper()} 任务 (sample: {tid})\n")
        md_lines.append(f"主指标: {MAIN_METRIC[task]}\n")
        md_lines.append("| 方法 | 主指标 | 完整分数 |")
        md_lines.append("|------|--------|----------|")
        for model in MODELS:
            if model not in comp["models"]:
                continue
            m = comp["models"][model]
            metric_val = m["scores"].get(MAIN_METRIC[task], 0)
            scores_str = ", ".join(f"{k}={v:.2f}" for k, v in m["scores"].items())
            md_lines.append(f"| {m['label']} | {metric_val:.2f} | {scores_str} |")
        md_lines.append("")

        for model in MODELS:
            if model not in comp["models"]:
                continue
            m = comp["models"][model]
            md_lines.append(f"\n### {m['label']}\n")
            md_lines.append(f"```\n{truncate_response(m['response'])}\n```\n")

    with open(OUTPUT / "appendix_comparison.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\nComparison saved to: {OUTPUT / 'appendix_comparison.md'}")

    # 复制 MatPlot 图
    print("\nCopying MatPlot figures...")
    copy_matplot_figures(best_ids)

    print(f"\nAll outputs in: {OUTPUT}")


if __name__ == "__main__":
    main()
