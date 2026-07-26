#!/usr/bin/env python3
"""重跑 QuIP#@2 在 MatPlot #9/#11/#36 上的生成，保存 output.png/gt/code/stderr。
用 quip_eval_qwen3.load_quip_model 加载（HF base + 逐层替换 QuantizedLinear）。
在远程 bl_quip env 下运行（n2 GPU0）。
"""
import sys, os, json, shutil, re
from pathlib import Path

PROJECT_ROOT = Path("/home/wangsf/maosw/quant_agent")
QUIP_PATH = PROJECT_ROOT / "baselines" / "quip-sharp"
sys.path.insert(0, str(PROJECT_ROOT / "eval"))
sys.path.insert(0, str(QUIP_PATH))
os.chdir(str(PROJECT_ROOT))

import yaml
import torch
from edge_task.tasks.matplot_task import MatPlotTask
from quip_eval_qwen3 import load_quip_model

QUANT_PATH = str(QUIP_PATH / "ckpt" / "qwen3_2bit_pad")
BASE_HF = "/home/wangsf/maosw/used/model/qwen3_14B_quip_padded"
DEVICE = "cuda:0"


def strip_think(text):
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


class QuIPClient:
    """包装 load_quip_model 返回的 model+tok，实现 chat() 接口兼容 task.run_item。"""
    def __init__(self, quant_path, base_hf, device):
        print(f"Loading QuIP# model: quant={quant_path} base={base_hf} ...")
        self.model, self.tok = load_quip_model(quant_path, base_hf, device)
        self.device = device
        print("QuIP# model loaded.")

    def chat(self, messages, json_mode=False, stop=None):
        try:
            text = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                text = self.tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                text = ""
                for m in messages:
                    role, content = m["role"], m["content"]
                    if role == "system":
                        text += f"<|im_start|>system\n{content}<|im_end|>\n"
                    elif role == "user":
                        text += f"<|im_start|>user\n{content}<|im_end|>\n"
                text += "<|im_start|>assistant\n"

        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        gen_kwargs = {"max_new_tokens": 4096, "do_sample": False,
                       "temperature": None, "top_p": None, "top_k": None}
        if stop:
            from transformers import StoppingCriteria, StoppingCriteriaList
            stop_ids = [self.tok.encode(s, add_special_tokens=False) for s in stop]

            class StopOnTokens(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    for sid in stop_ids:
                        if input_ids[0][-len(sid):].tolist() == sid:
                            return True
                    return False
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopOnTokens()])

        try:
            with torch.no_grad():
                outputs = self.model.generate(**inputs, **gen_kwargs)
            new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            content = self.tok.decode(new_tokens, skip_special_tokens=True)
            return strip_think(content)
        except Exception as e:
            print(f"  inference error: {e}")
            return ""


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

OUT_BASE = PROJECT_ROOT / "results" / "edge_matplot_3samp"
method = "quip2"
out_dir = OUT_BASE / method
out_dir.mkdir(parents=True, exist_ok=True)
workspace = str(out_dir / "matplot_workspace")

print(f"\n{'='*50}")
print(f"Method: {method}")
print(f"{'='*50}")

llm_client = QuIPClient(QUANT_PATH, BASE_HF, DEVICE)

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

print("\n\n=== QuIP# ALL DONE ===")
for p in sorted(out_dir.glob("*.png")):
    print(f"  {p.name} ({p.stat().st_size} bytes)")
