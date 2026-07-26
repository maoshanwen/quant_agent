"""MatPlotAgent benchmark adapter — wraps the original project's pipeline.

Uses the original MatPlotAgent code execution workflow:
  1. PlotAgent generates code from instruction
  2. Code is executed to produce a plot
  3. Evaluation: code executability + plot generation

The original GPT-4V visual scoring is replaced by execution-based metrics
(no API key needed). For local models, we route through the existing
MODEL_CONFIG mechanism (OpenAI-compatible endpoint).
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from .base import BaseTask, EvalResult

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
QUANT_TASK_ROOT = PROJECT_ROOT / "eval" / "edge_task"
MATPLOT_ROOT = QUANT_TASK_ROOT / "MatPlotAgent"


def _extract_code(response: str) -> str:
    patterns = [
        r"```python\s*\n(.*?)```",
        r"```\s*\n(.*?)```",
    ]
    for pat in patterns:
        m = re.search(pat, response, re.DOTALL)
        if m:
            return m.group(1).strip()
    # Fallback: 模型生成了开头的 ```python 但未闭合（常见于低比特量化模型
    # 因 max_tokens 截断或退化导致缺少结尾 ```），提取开头之后的所有内容
    m = re.search(r"```python\s*\n(.*)", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*\n(.*)", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    return response.strip()


# Snippet appended to every generated script: after the plot code runs, introspect
# the live matplotlib figure(s) and dump structural features to fig_meta.json. This
# gives graded, correctness-oriented metrics (title/labels/legend/data present) beyond
# the binary "did it run" check — entirely local, no VLM/API needed.
_INTROSPECT_SNIPPET = """
# ---- structured figure introspection (injected by evaluator) ----
try:
    import json as _json
    import matplotlib.pyplot as _plt
    _figs = [_plt.figure(_n) for _n in _plt.get_fignums()] or [_plt.gcf()]
    _meta = {"num_figures": len(_figs), "num_axes": 0, "num_lines": 0,
             "num_patches": 0, "num_collections": 0, "num_images": 0,
             "num_data_points": 0, "has_title": False, "has_xlabel": False,
             "has_ylabel": False, "has_legend": False, "has_ticks": False}
    for _f in _figs:
        _st = getattr(_f, "_suptitle", None)
        if _st is not None and _st.get_text().strip():
            _meta["has_title"] = True
        for _ax in _f.get_axes():
            _meta["num_axes"] += 1
            _lines = _ax.get_lines()
            _meta["num_lines"] += len(_lines)
            for _ln in _lines:
                try:
                    _meta["num_data_points"] += int(len(_ln.get_xdata()))
                except Exception:
                    pass
            _meta["num_patches"] += len(_ax.patches)
            _meta["num_collections"] += len(_ax.collections)
            _meta["num_images"] += len(_ax.images)
            if _ax.get_title().strip():
                _meta["has_title"] = True
            if _ax.get_xlabel().strip():
                _meta["has_xlabel"] = True
            if _ax.get_ylabel().strip():
                _meta["has_ylabel"] = True
            if _ax.get_legend() is not None:
                _meta["has_legend"] = True
            if len(_ax.get_xticks()) or len(_ax.get_yticks()):
                _meta["has_ticks"] = True
    with open("fig_meta.json", "w") as _fm:
        _json.dump(_meta, _fm)
except Exception:
    pass
# ---- end introspection ----
"""


def _classify_error(stderr: str) -> str:
    """Map stderr to a coarse error type for per-difficulty failure analysis."""
    if not stderr:
        return ""
    if "Timeout" in stderr:
        return "timeout"
    lines = [ln for ln in stderr.strip().splitlines() if ln.strip()]
    if not lines:
        return "unknown"
    last = lines[-1].strip()
    m = re.match(r"([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Interrupt|Exit))\b", last)
    if m:
        return m.group(1)
    return "unknown"


def _run_code_in_sandbox(code: str, work_dir: str, data_files: list[str]) -> dict:
    """Execute generated code in a temp directory, return execution results."""
    import shutil as _shutil

    fig_meta: dict = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        for src in data_files:
            dst = os.path.join(tmpdir, os.path.basename(src))
            with open(src, "rb") as fin, open(dst, "wb") as fout:
                fout.write(fin.read())

        code = code.replace("plt.show()", "plt.savefig('output.png', dpi=100, bbox_inches='tight')")
        if "plt.savefig" not in code:
            code += "\nimport matplotlib.pyplot as plt\nplt.savefig('output.png', dpi=100, bbox_inches='tight')\n"
        # Introspect the figure while it is still alive (before interpreter exit).
        code += _INTROSPECT_SNIPPET

        script_path = os.path.join(tmpdir, "plot_script.py")
        with open(script_path, "w") as f:
            f.write(code)

        exec_success = False
        stderr_output = ""
        stdout_output = ""
        try:
            python_bin = _shutil.which("python") or sys.executable
            result = subprocess.run(
                [python_bin, script_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=60,
                env={**os.environ, "MPLBACKEND": "Agg"},
            )
            exec_success = result.returncode == 0
            stderr_output = result.stderr
            stdout_output = result.stdout
        except subprocess.TimeoutExpired:
            stderr_output = "Timeout after 60s"
        except Exception as e:
            stderr_output = str(e)

        output_png = os.path.join(tmpdir, "output.png")
        plot_generated = os.path.exists(output_png) and os.path.getsize(output_png) > 100

        meta_path = os.path.join(tmpdir, "fig_meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as fm:
                    fig_meta = json.load(fm)
            except Exception:
                fig_meta = {}

        if work_dir:
            os.makedirs(work_dir, exist_ok=True)
            if plot_generated:
                _shutil.copy2(output_png, os.path.join(work_dir, "output.png"))
            if stderr_output:
                with open(os.path.join(work_dir, "stderr.txt"), "w") as f:
                    f.write(stderr_output)

    return {
        "exec_success": exec_success,
        "plot_generated": plot_generated,
        "stderr": stderr_output[:500],
        "error_type": _classify_error("" if exec_success else stderr_output),
        "fig_meta": fig_meta,
    }


class MatPlotTask(BaseTask):
    name = "matplot"

    def load_data(self, data_path: str, num_samples: int = 100,
                  difficulty: str = "all", **kwargs) -> list[dict]:
        level_files = {
            "L1": "L1_basic.json",
            "L2": "L2_data_driven.json",
            "L3": "L3_complex.json",
        }
        if difficulty != "all" and difficulty in level_files:
            levels = [difficulty]
        elif difficulty == "all" and os.path.exists(os.path.join(data_path, "L1_basic.json")):
            levels = ["L1", "L2", "L3"]
        else:
            levels = [None]

        items = []
        for level in levels:
            if level and level in level_files:
                json_path = os.path.join(data_path, level_files[level])
            else:
                json_path = os.path.join(data_path, "benchmark_instructions.json")
                level = None

            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if num_samples > 0:
                per_level = num_samples // len(levels) if len(levels) > 1 else num_samples
            else:
                per_level = len(data)
            for entry in data[:per_level]:
                data_dir = os.path.join(data_path, "data", str(entry["id"]))
                csv_files = []
                if os.path.isdir(data_dir):
                    csv_files = [
                        os.path.join(data_dir, f)
                        for f in os.listdir(data_dir)
                        if f.endswith(".csv") or f.endswith(".json")
                    ]
                item = {
                    "id": entry["id"],
                    "simple_instruction": entry["simple_instruction"],
                    "expert_instruction": entry["expert_instruction"],
                    "data_files": csv_files,
                }
                if level:
                    item["_difficulty"] = level
                items.append(item)
        return items

    def build_prompt(self, item: dict) -> list[dict]:
        sys_prompt = (
            "You are a helpful assistant that writes Python code to create "
            "matplotlib plots. Generate a complete, self-contained Python script. "
            "Output only the code in a ```python``` block."
        )
        user_msg = item["simple_instruction"]
        if item["data_files"]:
            user_msg += "\n\nData files available in the working directory:\n"
            for f in item["data_files"]:
                user_msg += f"  - {os.path.basename(f)}\n"

        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ]

    def evaluate(self, item: dict, response: str, workspace: str = "") -> EvalResult:
        code = _extract_code(response)

        if not code:
            logger.warning("[matplot #%s] No code extracted. Response preview: %s",
                           item["id"], response[:300])

        work_dir = ""
        if workspace:
            work_dir = os.path.join(workspace, f"example_{item['id']}")
            os.makedirs(work_dir, exist_ok=True)
            with open(os.path.join(work_dir, "code.py"), "w") as f:
                f.write(code)
            with open(os.path.join(work_dir, "response.txt"), "w") as f:
                f.write(response)
            gt_path = os.path.join(
                str(MATPLOT_ROOT), "benchmark_data", "ground_truth",
                f"example_{item['id']}.png",
            )
            if os.path.exists(gt_path):
                import shutil
                shutil.copy2(gt_path, os.path.join(work_dir, "ground_truth.png"))

        result = _run_code_in_sandbox(code, work_dir, item.get("data_files", []))

        if not result["exec_success"]:
            logger.warning("[matplot #%s] Exec failed. stderr: %s",
                           item["id"], result["stderr"][:300])

        fm = result.get("fig_meta") or {}
        has_data = 1.0 if (
            fm.get("num_lines", 0) + fm.get("num_patches", 0)
            + fm.get("num_collections", 0) + fm.get("num_images", 0)
        ) > 0 else 0.0
        has_title = 1.0 if fm.get("has_title") else 0.0
        has_xlabel = 1.0 if fm.get("has_xlabel") else 0.0
        has_ylabel = 1.0 if fm.get("has_ylabel") else 0.0
        has_legend = 1.0 if fm.get("has_legend") else 0.0
        # Graded completeness proxy — differentiates a bare plot from a fully
        # labelled one, so higher-difficulty degradation shows up as a lower score
        # even when the code still executes.
        plot_completeness = (has_data + has_title + has_xlabel + has_ylabel) / 4.0

        return EvalResult(
            task_name=self.name,
            task_id=str(item["id"]),
            scores={
                "exec_success": 1.0 if result["exec_success"] else 0.0,
                "plot_generated": 1.0 if result["plot_generated"] else 0.0,
                "has_data": has_data,
                "has_title": has_title,
                "has_xlabel": has_xlabel,
                "has_ylabel": has_ylabel,
                "has_legend": has_legend,
                "plot_completeness": plot_completeness,
            },
            metadata={
                "code_length": len(code),
                "stderr": result["stderr"],
                "error_type": result.get("error_type", ""),
                "fig_meta": fm,
                "difficulty": item.get("_difficulty", "all"),
            },
        )

    def run_item(self, item: dict, llm_client, **kwargs) -> EvalResult:
        messages = self.build_prompt(item)
        response = llm_client.chat(messages)
        logger.debug("[matplot #%s] Response length=%d", item["id"], len(response))
        result = self.evaluate(item, response, workspace=kwargs.get("workspace", ""))
        result.response = response
        return result
