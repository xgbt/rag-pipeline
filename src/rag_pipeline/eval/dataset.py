"""加载并校验 Golden Dataset（JSONL，每行一个 GoldenCase）。"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from rag_pipeline.errors import ContractValidationError, ParseFailedError
from rag_pipeline.schema import GoldenCase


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
