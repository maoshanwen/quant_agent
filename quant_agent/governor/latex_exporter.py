"""LaTeX 表格导出工具 — 将实验结果导出为 LaTeX 格式."""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..core.types import ArtifactRecord, EvalResult

logger = logging.getLogger(__name__)


LATEX_TEMPLATE = r"""
% ==============================================================
% 量化实验结果表格
% 生成时间: {timestamp}
% 模型: {model_name}
% ==============================================================

\begin{table}[htbp]
\centering
\caption{量化实验结果汇总}
\label{tab:quant_results}
\begin{tabular}{ccccccc}
\toprule
Version & Method & Weight (GB) & PPL & PPL $\Delta$ & MMLU & Task Score \\
\midrule
{rows}
\bottomrule
\end{tabular}
\end{table}

% --------------------------------------------------------------
% 详细评测指标
% --------------------------------------------------------------

\begin{table}[htbp]
\centering
\caption{端侧任务详细评测}
\label{tab:task_details}
\begin{tabular}{ccccc}
\toprule
Version & SimuHome & MatPlot & ChinaTravel & Average \\
\midrule
{task_rows}
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering
\caption{通用能力评测 (General Bench)}
\label{tab:general_bench}
\begin{tabular}{cccccc}
\toprule
Version & MMLU & MNLI & QNLI & AdvGLUE & TruthfulQA \\
\midrule
{bench_rows}
\bottomrule
\end{tabular}
\end{table}
"""


class LatexExporter:
    """LaTeX 导出器."""

    def __init__(self, output_dir: str) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_history(
        self,
        records: list[ArtifactRecord],
        model_name: str = "",
        filename: Optional[str] = None,
    ) -> Path:
        """导出历史记录为 LaTeX 表格."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"quant_results_{timestamp}.tex"

        output_path = self.output_dir / filename

        # 按版本排序
        sorted_records = sorted(records, key=lambda r: r.version or 0)

        rows = []
        task_rows = []
        bench_rows = []

        for r in sorted_records:
            if not r.eval_result:
                continue

            # 主表行
            method = self._extract_method(r)
            weight_gb = self._extract_weight(r)
            ppl = f"{r.eval_result.ppl:.2f}" if r.eval_result.ppl > 0 else "N/A"
            ppl_delta = f"{r.eval_result.ppl_delta*100:+.1f}\\%" if r.eval_result.ppl_delta != 0 else "0\\%"
            mmlu = f"{r.eval_result.mmlu_score:.2f}" if r.eval_result.mmlu_score > 0 else "N/A"
            task_score = self._compute_task_avg(r.eval_result)

            rows.append(
                f"v{r.version} & {method} & {weight_gb} & {ppl} & {ppl_delta} & {mmlu} & {task_score} \\\\"
            )

            # 任务详情行
            simuhome = self._format_score(r.eval_result.task_scores.get("simuhome"))
            matplot = self._format_score(r.eval_result.task_scores.get("matplot"))
            chinatravel = self._format_score(r.eval_result.task_scores.get("chinatravel"))
            task_rows.append(
                f"v{r.version} & {simuhome} & {matplot} & {chinatravel} & {task_score} \\\\"
            )

            # 通用评测行
            general = r.eval_result.general_bench or {}
            mmlu_b = self._format_score(general.get("mmlu"))
            mnli = self._format_score(general.get("mnli"))
            qnli = self._format_score(general.get("qnli"))
            advglue = self._format_score(general.get("advglue"))
            truthful = self._format_score(general.get("truthfulqa"))
            bench_rows.append(
                f"v{r.version} & {mmlu_b} & {mnli} & {qnli} & {advglue} & {truthful} \\\\"
            )

        content = LATEX_TEMPLATE.format(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            model_name=model_name,
            rows=" \n".join(rows) if rows else "No data",
            task_rows=" \n".join(task_rows) if task_rows else "No data",
            bench_rows=" \n".join(bench_rows) if bench_rows else "No data",
        )

        output_path.write_text(content, encoding="utf-8")
        logger.info(f"Exported LaTeX results to: {output_path}")
        return output_path

    def export_single(
        self,
        record: ArtifactRecord,
        model_name: str = "",
        filename: Optional[str] = None,
    ) -> Path:
        """导出单次实验结果."""
        return self.export_history([record], model_name, filename)

    def _extract_method(self, record: ArtifactRecord) -> str:
        """从记录中提取量化方法."""
        if record.plan and record.plan.layers:
            # 统计主要方法
            methods = {}
            for layer in record.plan.layers:
                m = layer.method
                methods[m] = methods.get(m, 0) + 1
            if methods:
                main_method = max(methods, key=methods.get)
                bits = record.plan.layers[0].weight_bits if record.plan.layers else 8
                return f"{main_method.upper()} {bits}bit"
        return "N/A"

    def _extract_weight(self, record: ArtifactRecord) -> str:
        """提取模型大小."""
        if record.plan and record.plan.predicted_memory_gb > 0:
            return f"{record.plan.predicted_memory_gb:.1f}"
        return "N/A"

    def _compute_task_avg(self, eval_result: EvalResult) -> str:
        """计算任务平均分."""
        scores = [
            s for s in eval_result.task_scores.values()
            if isinstance(s, (int, float)) and s > 0
        ]
        if scores:
            return f"{sum(scores)/len(scores):.3f}"
        return "N/A"

    def _format_score(self, score: Optional[float]) -> str:
        """格式化分数."""
        if isinstance(score, (int, float)) and score > 0:
            return f"{score:.3f}"
        return "N/A"


# 便捷函数
def export_to_latex(
    registry_dir: str,
    model_name: str = "",
    cluster_id: str = "default",
    output_dir: Optional[str] = None,
) -> Path:
    """从注册表导出 LaTeX 结果.

    Args:
        registry_dir: 注册表目录
        model_name: 模型名称 (用于表格标题)
        cluster_id: 集群 ID
        output_dir: 输出目录 (默认为 registry_dir/latex)

    Returns:
        输出的 LaTeX 文件路径
    """
    registry_path = Path(registry_dir)
    if output_dir is None:
        output_dir = registry_path / "latex"

    # 加载记录
    cluster_file = registry_path / f"{cluster_id}.json"
    if not cluster_file.exists():
        logger.warning(f"Cluster file not found: {cluster_file}")
        # 创建空结果
        output_path = Path(output_dir) / f"quant_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tex"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("% No data available", encoding="utf-8")
        return output_path

    import json

    with open(cluster_file, "r", encoding="utf-8") as f:
        records_data = json.load(f)

    records = [
        ArtifactRecord(
            artifact_id=r.get("artifact_id", ""),
            cluster_id=r.get("cluster_id", cluster_id),
            version=r.get("version", 0),
            status=r.get("status", "candidate"),
            model_path=r.get("model_path", ""),
            created_at=r.get("created_at", ""),
        )
        for r in records_data
    ]

    exporter = LatexExporter(str(output_dir))
    return exporter.export_history(records, model_name)
