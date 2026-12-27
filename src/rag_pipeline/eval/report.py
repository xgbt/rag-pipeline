"""评测报告读写与回归门禁判断。"""

from __future__ import annotations

from pathlib import Path

from rag_pipeline.errors import ContractValidationError, ParseFailedError
from rag_pipeline.schema import EvalReport


def load_eval_report(path: str | Path) -> EvalReport:
    """读取并校验基线 ``EvalReport`` JSON。"""
    report_path = Path(path)
    try:
        payload = report_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ParseFailedError(
            "无法读取评测基线报告",
            details={"path": str(report_path), "error": str(exc)},
        ) from exc
    try:
        return EvalReport.model_validate_json(payload)
    except ValueError as exc:
        raise ContractValidationError(
            "评测基线报告不符合 EvalReport 契约",
            details={"path": str(report_path), "error": str(exc)},
        ) from exc


def write_eval_report(report: EvalReport, output_path: str | Path) -> Path:
    """写出结构化评测报告并返回实际写入路径。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def evaluate_gates(
    report: EvalReport,
    *,
    min_recall: float | None,
    min_mrr: float | None,
    baseline: EvalReport | None,
) -> list[str]:
    """返回不满足阈值或基线时的中文门禁失败列表；空列表表示全部通过。"""
    failures: list[str] = []
    if min_recall is not None and report.recall_at_k < min_recall:
        failures.append(f"Recall@{report.top_k} {report.recall_at_k:.4f} 低于阈值 {min_recall:.4f}")
    if min_mrr is not None and report.mrr < min_mrr:
        failures.append(f"MRR {report.mrr:.4f} 低于阈值 {min_mrr:.4f}")
    if baseline is not None:
        if report.recall_at_k + 1e-12 < baseline.recall_at_k:
            failures.append(
                f"Recall@{report.top_k} {report.recall_at_k:.4f} "
                f"低于基线 {baseline.recall_at_k:.4f}"
            )
        if report.mrr + 1e-12 < baseline.mrr:
            failures.append(f"MRR {report.mrr:.4f} 低于基线 {baseline.mrr:.4f}")
    return failures
