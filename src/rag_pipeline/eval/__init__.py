"""M6 离线检索评测：数据集/报告 I/O、RRF 融合、指标与门禁入口。"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from rag_pipeline.application.evaluation import EvalRunner, QuestionEmbedder
from rag_pipeline.domain import (
    EvalReport,
    FusedHit,
    GoldenCase,
    evaluate_gates,
    reciprocal_rank_fusion,
)
from rag_pipeline.errors import ContractValidationError, ParseFailedError

__all__ = [
    "EvalRunner",
    "FusedHit",
    "QuestionEmbedder",
    "evaluate_gates",
    "load_eval_report",
    "load_golden_cases",
    "reciprocal_rank_fusion",
    "write_eval_report",
]


def load_golden_cases(path: str | Path) -> list[GoldenCase]:
    """读取 JSONL 评测集；空行忽略，重复 case_id 与契约错误显式拒绝。"""
    dataset_path = Path(path)
    try:
        lines = dataset_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ParseFailedError(
            "无法读取评测数据集",
            details={"path": str(dataset_path), "error": str(exc)},
        ) from exc

    cases: list[GoldenCase] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            case = GoldenCase.model_validate_json(line)
        except ValidationError as exc:
            raise ContractValidationError(
                "评测数据集行不符合 GoldenCase 契约",
                details={
                    "path": str(dataset_path),
                    "line": line_number,
                    "error": str(exc),
                },
            ) from exc
        if case.case_id in seen_ids:
            raise ContractValidationError(
                "评测数据集包含重复 case_id",
                details={"path": str(dataset_path), "case_id": case.case_id},
            )
        seen_ids.add(case.case_id)
        cases.append(case)

    if not cases:
        raise ContractValidationError(
            "评测数据集不能为空",
            details={"path": str(dataset_path)},
        )
    return cases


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
