#!/usr/bin/env python3
"""Summarize all cross_model_bench JSON results."""
import json, os, glob

OUTDIR = "results/cross_model_bench"
for f in sorted(glob.glob(os.path.join(OUTDIR, "*.json"))):
    name = os.path.basename(f).replace(".json", "")
    try:
        d = json.load(open(f))
        ppl = d.get("ppl", {}).get("ppl", "N/A")
        b = d.get("general_bench", {})
        mmlu = b.get("mmlu", {}).get("mmlu_accuracy", "?")
        mnli = b.get("mnli", {}).get("mnli_accuracy", "?")
        qnli = b.get("qnli", {}).get("qnli_accuracy", "?")
        adv = b.get("advglue", {}).get("advglue_accuracy", "?")
        tqa1 = b.get("truthfulqa", {}).get("tqa_mc1", "?")
        tqa2 = b.get("truthfulqa", {}).get("tqa_mc2", "?")
        if isinstance(ppl, float):
            print(f"{name:25s}  PPL={ppl:8.3f}  MMLU={mmlu}  MNLI={mnli}  QNLI={qnli}  advGLUE={adv}  TQA={tqa1}/{tqa2:.3f}")
        else:
            print(f"{name:25s}  PPL={ppl}  MMLU={mmlu}  MNLI={mnli}  QNLI={qnli}  advGLUE={adv}  TQA={tqa1}/{tqa2}")
    except Exception as e:
        print(f"{name:25s}  ERROR: {e}")
