#!/usr/bin/env python3
"""在3个MatPlot样本上快速评测FP16和OmniQuant@2，为论文制作对比图"""
import sys, os, json, shutil
from pathlib import Path

PROJECT_ROOT = Path("/home/wangsf/maosw/quant_agent")
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from edge_task.llm_client import LocalModelClient
from edge_task.tasks.matplot_task import MatPlotTask
import yaml

# 配置
CFG_PATH = PROJECT_ROOT / "eval/edge_task/config_stratified.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)

task_cfg = config["tasks"]["matplot"]
data_path = str(PROJECT_ROOT / task_cfg["data_path"])

# 加载数据
task = MatPlotTask()
items = task.load_data(data_path, difficulty=task_cfg.get("difficulty","all"),
                       num_samples=task_cfg.get("num_samples",60))

# 过滤目标样本
TARGET_IDS = {"9", "11", "36"}
target_items = []
for item in items:
    tid = str(item.get("id", item.get("uid", item.get("_query_id", ""))))
    if tid in TARGET_IDS:
        target_items.append(item)
        print(f"Found sample #{tid}")

print(f"\nTotal target items: {len(target_items)}")

# 评测方法
METHODS = {
    "fp16": "/home/wangsf/maosw/used/model/qwen3_14B",
    "omni2": "/home/wangsf/maosw/used/model/qwen3_14B_omni_2bit",
}

OUT_BASE = PROJECT_ROOT / "results" / "edge_matplot_3samp"

for method, model_path in METHODS.items():
    out_dir = OUT_BASE / method
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = str(out_dir / "matplot_workspace")

    print(f"\n{'='*50}")
    print(f"Method: {method} (model={model_path})")
    print(f"{'='*50}")

    llm_client = LocalModelClient(
        model_path=model_path,
        temperature=0,
        max_tokens=4096,
        device="auto",
    )

    results = []
    for i, item in enumerate(target_items):
        tid = str(item.get("id", item.get("uid", item.get("_query_id", i))))
        print(f"\n[{i+1}/{len(target_items)}] sample #{tid} ...")
        try:
            result = task.run_item(item, llm_client, workspace=workspace)
            results.append(result)
            print(f"  scores: {result.scores}")
            print(f"  metadata: {result.metadata}")
        except Exception as e:
            print(f"  ERROR: {e}")

    # 保存结果
    data = [
        {
            "task_name": r.task_name,
            "task_id": r.task_id,
            "scores": r.scores,
            "metadata": r.metadata,
            "response": r.response,
        }
        for r in results
    ]
    with open(out_dir / "matplot_results.json", "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    # 复制output.png
    for tid in TARGET_IDS:
        src = Path(workspace) / f"example_{tid}" / "output.png"
        dst = out_dir / f"matplot_{method}_{tid}.png"
        if src.exists():
            shutil.copy(src, dst)
            print(f"  Copied {src.name} -> {dst.name} ({src.stat().st_size} bytes)")
        else:
            print(f"  WARNING: {src} not found")

    print(f"\n{method} done. Results in {out_dir}")

print("\n\n=== ALL DONE ===")
