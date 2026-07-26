#!/usr/bin/env python3
"""重跑 v1/v2 旗舰版在 MatPlot #9/#11/#36 上的生成，保存 output.png/gt/code/stderr。
用于论文附录 F.3 方法×样本组合图。在远程 quant_agent env 下运行。
"""
import sys, os, json, shutil
from pathlib import Path

PROJECT_ROOT = Path("/home/wangsf/maosw/quant_agent")
sys.path.insert(0, str(PROJECT_ROOT / "eval"))
os.chdir(str(PROJECT_ROOT))

import yaml
from edge_task.llm_client import LocalModelClient
from edge_task.tasks.matplot_task import MatPlotTask

CFG_PATH = PROJECT_ROOT / "eval/edge_task/config_stratified.yaml"
with open(CFG_PATH) as f:
    config = yaml.safe_load(f)

task_cfg = config["tasks"]["matplot"]
data_path = str(PROJECT_ROOT / task_cfg["data_path"])

task = MatPlotTask()
items = task.load_data(data_path, difficulty=task_cfg.get("difficulty", "all"),
                       num_samples=task_cfg.get("num_samples", 60))

TARGET_IDS = {"9", "11", "36"}
target_items = []
for item in items:
    tid = str(item.get("id", item.get("uid", item.get("_query_id", ""))))
    if tid in TARGET_IDS:
        target_items.append(item)
        print(f"Found sample #{tid}")
print(f"\nTotal target items: {len(target_items)}")
if len(target_items) < 3:
    print("WARNING: 未找到全部 3 个目标样本，检查数据 ID 字段")

METHODS = {
    "v2": "/home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_v2_fq",
    "v1": "/home/wangsf/maosw/used/model/qwen3_14B_wsq2_rotvq8_qat_fq",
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

    for i, item in enumerate(target_items):
        tid = str(item.get("id", item.get("uid", item.get("_query_id", i))))
        print(f"\n[{i+1}/{len(target_items)}] sample #{tid} ...")
        try:
            result = task.run_item(item, llm_client, workspace=workspace)
            print(f"  scores: {result.scores}")
        except Exception as e:
            print(f"  ERROR: {e}")

        ws_dir = Path(workspace) / f"example_{tid}"
        for fname, suffix in [("output.png", "output.png"), ("ground_truth.png", "gt.png"),
                              ("code.py", "code.py"), ("stderr.txt", "stderr.txt"),
                              ("response.txt", "response.txt")]:
            src = ws_dir / fname
            if src.exists():
                dst = out_dir / f"matplot_{method}_{tid}_{suffix}"
                shutil.copy(src, dst)
                print(f"  saved {suffix} ({src.stat().st_size} bytes)")
            else:
                print(f"  no {fname}")

    del llm_client
    import gc; gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass

print("\n\n=== ALL DONE ===")
for method in METHODS:
    d = OUT_BASE / method
    print(f"\n{method}:")
    for p in sorted(d.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size} bytes)")
