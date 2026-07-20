#!/usr/bin/env python
"""LaTeX table generator — AAAI/NeurIPS booktabs style.

Reads JSON result files from run_comprehensive_eval.py and generates
publication-ready LaTeX tables for Overleaf.

Usage:
    # From result files
    python scripts/latex_table.py \
        --input results/fp16_eval.json results/awq_eval.json results/nf4_eval.json \
        --output results/tables.tex

    # Programmatic
    from scripts.latex_table import generate_all_tables
    latex = generate_all_tables([result_dict_1, result_dict_2, ...])
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _fmt(v, fmt=".4f"):
    if v is None or v == "":
        return "--"
    if isinstance(v, str):
        return v
    return f"{v:{fmt}}"


def _best_marker(values: list, idx: int, lower_better: bool = True) -> str:
    filtered = [(i, v) for i, v in enumerate(values) if v is not None and v != ""]
    if not filtered:
        return ""
    best_i = min(filtered, key=lambda x: x[1])[0] if lower_better else max(filtered, key=lambda x: x[1])[0]
    return r"\textbf" if idx == best_i else ""


def generate_main_table(results: list[dict], caption: str = "", label: str = "tab:main-results") -> str:
    if not caption:
        model_name = results[0].get("metadata", {}).get("model_name", "LLM") if results else "LLM"
        base_name = model_name.split("_")[0] + "-" + model_name.split("_")[1] if "_" in model_name else model_name
        caption = f"Quantization method comparison on {base_name} (A100)."

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"Method & Bits & PPL$\downarrow$ & MMLU$\uparrow$ & MNLI$\uparrow$ & QNLI$\uparrow$ & AdvGLUE$\uparrow$ & TQA-MC2$\uparrow$ & Decode$\uparrow$ \\",
        r"\midrule",
    ]

    ppl_vals = [r.get("ppl", {}).get("ppl") for r in results]
    mmlu_vals = [r.get("general_bench", {}).get("mmlu", {}).get("mmlu_accuracy") for r in results]
    decode_vals = [r.get("hardware", {}).get("decode_tok_per_s") for r in results]

    for i, r in enumerate(results):
        name = r.get("display_name", r.get("model_type", "Model"))
        bits = _fmt(r.get("metadata", {}).get("effective_bits"), ".3f")
        ppl = r.get("ppl", {}).get("ppl")
        gb = r.get("general_bench", {})
        mmlu = gb.get("mmlu", {}).get("mmlu_accuracy")
        mnli = gb.get("mnli", {}).get("mnli_accuracy")
        qnli = gb.get("qnli", {}).get("qnli_accuracy")
        advglue = gb.get("advglue", {}).get("advglue_accuracy")
        tqa = gb.get("truthfulqa", {}).get("tqa_mc2")
        decode = r.get("hardware", {}).get("decode_tok_per_s")

        ppl_s = rf"\textbf{{{_fmt(ppl)}}}" if _best_marker(ppl_vals, i, True) else _fmt(ppl)
        mmlu_s = rf"\textbf{{{_fmt(mmlu)}}}" if _best_marker(mmlu_vals, i, False) else _fmt(mmlu)

        row = (f"  {name} & {bits} & {ppl_s} & {mmlu_s} & "
               f"{_fmt(mnli)} & {_fmt(qnli)} & {_fmt(advglue)} & "
               f"{_fmt(tqa)} & {_fmt(decode, '.1f')} \\\\")
        lines.append(row)

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_performance_table(results: list[dict], caption: str = "", label: str = "tab:performance") -> str:
    # Detect benchmark input/output config from first result
    hw0 = results[0].get("hardware", {}) if results else {}
    bench_configs = hw0.get("bench_configs", [])
    if bench_configs:
        in_len = bench_configs[0].get("input_length", "?")
        out_len = bench_configs[0].get("output_length", "?")
    else:
        in_len = hw0.get("input_length", "?")
        out_len = hw0.get("output_length", "?")

    if not caption:
        caption = f"Inference performance (input={in_len}, output={out_len} tokens)."

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"Method & Bits & Size(GB) & Mem(GB) & Prefill & Decode & TPOT(ms) & TTFT(ms) & Load(s) \\",
        r"\midrule",
    ]

    for r in results:
        name = r.get("display_name", r.get("model_type", "Model"))
        meta = r.get("metadata", {})
        hw = r.get("hardware", {})

        bits = _fmt(meta.get("effective_bits"), ".3f")
        size = _fmt(meta.get("model_size_gb"), ".1f")
        mem = _fmt(hw.get("peak_memory_gb"), ".1f")
        prefill = _fmt(hw.get("prefill_tok_per_s"), ".1f")
        decode = _fmt(hw.get("decode_tok_per_s"), ".1f")
        tpot = _fmt(hw.get("tpot_ms"), ".2f")
        ttft = _fmt(hw.get("ttft_ms"), ".1f")
        load = _fmt(r.get("load_time_seconds"), ".0f")

        row = f"  {name} & {bits} & {size} & {mem} & {prefill} & {decode} & {tpot} & {ttft} & {load} \\\\"
        lines.append(row)

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_edge_table(results: list[dict], caption: str = "", label: str = "tab:edge-tasks") -> str:
    if not caption:
        caption = "Edge task evaluation results."

    has_simuhome = any(r.get("edge_tasks", {}).get("simuhome") for r in results)
    has_chinatravel = any(r.get("edge_tasks", {}).get("chinatravel") for r in results)
    has_matplot = any(r.get("edge_tasks", {}).get("matplot") for r in results)

    if not (has_simuhome or has_chinatravel or has_matplot):
        return ""

    cols = ["Method"]
    col_spec = "l"
    if has_simuhome:
        cols += ["SimuHome", "Action", "Goal"]
        col_spec += "ccc"
    if has_chinatravel:
        cols += ["ChinaTravel"]
        col_spec += "c"
    if has_matplot:
        cols += ["MatPlot"]
        col_spec += "c"

    header = " & ".join(cols) + r" \\"

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{@{{}}{col_spec}@{{}}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]

    for r in results:
        name = r.get("display_name", r.get("model_type", "Model"))
        edge = r.get("edge_tasks", {})
        vals = [name]

        if has_simuhome:
            sh = edge.get("simuhome", {})
            vals.append(_fmt(sh.get("score")))
            vals.append(_fmt(sh.get("action_match")))
            vals.append(_fmt(sh.get("goal_coverage")))
        if has_chinatravel:
            ct = edge.get("chinatravel", {})
            vals.append(_fmt(ct.get("schema_pass", ct.get("score"))))
        if has_matplot:
            mp = edge.get("matplot", {})
            vals.append(_fmt(mp.get("score")))

        row = "  " + " & ".join(vals) + r" \\"
        lines.append(row)

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def generate_all_tables(results: list[dict]) -> str:
    sections = []

    sections.append("% " + "=" * 60)
    sections.append("% Auto-generated by scripts/latex_table.py")
    sections.append("% Requires: \\usepackage{booktabs}")
    sections.append("% " + "=" * 60)
    sections.append("")

    main = generate_main_table(results)
    sections.append(main)
    sections.append("")

    perf = generate_performance_table(results)
    sections.append(perf)
    sections.append("")

    edge = generate_edge_table(results)
    if edge:
        sections.append(edge)
        sections.append("")

    return "\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from eval results")
    parser.add_argument("--input", type=str, nargs="+", required=True, help="JSON result files")
    parser.add_argument("--output", type=str, default="results/tables.tex", help="Output .tex file")
    args = parser.parse_args()

    results = []
    for path in args.input:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            results.extend(data)
        else:
            results.append(data)

    latex = generate_all_tables(results)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(latex)

    print(f"LaTeX tables written to: {args.output}")
    print(f"  {len(results)} model(s)")


if __name__ == "__main__":
    main()
