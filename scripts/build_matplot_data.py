#!/usr/bin/env python
"""Construct verified reference MatPlot code via DeepSeek + execution check.

Generate plotting code with DeepSeek (N candidates), verify each by executing in
the EXISTING sandbox (must run + produce a non-trivial plot). Optionally rank by
SSIM against the ground-truth image when available. Keep the best passer.

Outputs (dual purpose):
  - {out}.gold.jsonl : verified reference code for eval gold answers
  - {out}.sft.jsonl  : chat-format SFT samples (instruction -> code) for QLoRA

Usage:
  python scripts/build_matplot_data.py \
      --data-dir eval/edge_task/eval_stratified/matplot \
      --out data/qlora/matplot --n-candidates 4
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "eval"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from deepseek_client import DeepSeekClient  # noqa: E402
from edge_task.tasks import matplot_task as mp  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_mp")

LEVEL_FILES = {"L1": "L1_basic.json", "L2": "L2_data_driven.json", "L3": "L3_complex.json"}

SYSTEM = (
    "You are an expert Python data-visualization engineer. Given an instruction, "
    "write a COMPLETE, self-contained matplotlib script that produces the described "
    "plot. If a data file is mentioned (e.g. data.csv), read it from the current "
    "directory. Output ONLY a single ```python code block, no prose."
)


def data_preview(data_files, max_bytes=800):
    previews = []
    for f in data_files:
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                head = fh.read(max_bytes)
            previews.append(f"### {os.path.basename(f)} (preview)\n{head}")
        except Exception:
            pass
    return "\n".join(previews)


def build_messages(item):
    instr = item.get("expert_instruction") or item.get("simple_instruction", "")
    dp = data_preview(item.get("data_files", []))
    user = instr + (f"\n\n{dp}" if dp else "")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], instr


def try_ssim(work_png, gt_png):
    """Return SSIM in [0,1] if both images + skimage available, else None."""
    try:
        import numpy as np
        from PIL import Image
        from skimage.metrics import structural_similarity as ssim
        a = np.array(Image.open(work_png).convert("L").resize((256, 256)))
        b = np.array(Image.open(gt_png).convert("L").resize((256, 256)))
        return float(ssim(a, b))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="eval/edge_task/eval_stratified/matplot")
    ap.add_argument("--out", default="data/qlora/matplot")
    ap.add_argument("--n-candidates", type=int, default=4)
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--gt-dir", default="eval/edge_task/MatPlotAgent/benchmark_data/ground_truth")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    data_dir = PROJECT_ROOT / args.data_dir
    gt_dir = PROJECT_ROOT / args.gt_dir
    client = DeepSeekClient(model=args.model)

    items = []
    for level, fname in LEVEL_FILES.items():
        fp = data_dir / fname
        if not fp.exists():
            continue
        for entry in json.load(open(fp, encoding="utf-8")):
            data_dir_id = data_dir / "data" / str(entry["id"])
            csvs = []
            if data_dir_id.is_dir():
                csvs = [str(data_dir_id / f) for f in os.listdir(data_dir_id)
                        if f.endswith((".csv", ".json"))]
            entry["data_files"] = csvs
            entry["_difficulty"] = level
            items.append(entry)
    if args.limit:
        items = items[: args.limit]
    logger.info("Loaded %d MatPlot items", len(items))

    out_base = PROJECT_ROOT / args.out
    out_base.parent.mkdir(parents=True, exist_ok=True)
    gold_f = open(f"{out_base}.gold.jsonl", "w", encoding="utf-8")
    sft_f = open(f"{out_base}.sft.jsonl", "w", encoding="utf-8")

    import tempfile
    n_gold = n_sft = 0
    for i, item in enumerate(items):
        messages, instr = build_messages(item)
        gt_png = gt_dir / f"example_{item['id']}.png"

        best = None  # (passed, ssim_or_-1, code)
        for c in range(args.n_candidates):
            temp = args.temperature if c > 0 else 0.2
            try:
                text = client.chat(messages, temperature=temp)
            except Exception as e:
                logger.warning("[%s] cand %d err: %s", item["id"], c, e)
                continue
            code = mp._extract_code(text)
            if not code:
                continue
            with tempfile.TemporaryDirectory() as wd:
                res = mp._run_code_in_sandbox(code, wd, item.get("data_files", []))
                passed = res["exec_success"] and res["plot_generated"]
                sim = -1.0
                if passed and gt_png.exists():
                    wpng = os.path.join(wd, "output.png")
                    if os.path.exists(wpng):
                        s = try_ssim(wpng, str(gt_png))
                        sim = s if s is not None else -1.0
            cand = (passed, sim, code)
            if best is None or cand[:2] > best[:2]:
                best = cand
            if passed and sim < 0:  # passed, no GT to compare -> good enough
                pass

        if best is None:
            logger.info("[%d/%d] id=%s (%s): no code", i + 1, len(items), item["id"], item["_difficulty"])
            continue

        passed, sim, code = best
        logger.info("[%d/%d] id=%s (%s): exec=%s ssim=%.3f",
                    i + 1, len(items), item["id"], item["_difficulty"], passed, sim)

        if passed:
            sft_f.write(json.dumps({
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": instr},
                    {"role": "assistant", "content": f"```python\n{code}\n```"},
                ],
                "meta": {"id": item["id"], "difficulty": item["_difficulty"], "ssim": sim},
            }, ensure_ascii=False) + "\n")
            n_sft += 1
            gold_f.write(json.dumps({
                "id": item["id"], "difficulty": item["_difficulty"],
                "code": code, "ssim": sim, "exec_success": True,
            }, ensure_ascii=False) + "\n")
            n_gold += 1

        gold_f.flush()
        sft_f.flush()

    gold_f.close()
    sft_f.close()
    logger.info("DONE. SFT=%d GOLD=%d (out: %s.sft.jsonl / %s.gold.jsonl)",
                n_sft, n_gold, out_base, out_base)


if __name__ == "__main__":
    main()
