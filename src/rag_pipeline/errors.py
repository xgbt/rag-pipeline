"""流水线边界使用的结构化错误分类。"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import ClassVar

from pydantic import JsonValue


class ErrorCode(StrEnum):
    """稳定的机器可读错误分类。"""

    UNSUPPORTED_INPUT = "unsupported_input"
    PARSE_FAILED = "parse_failed"
    VALIDATION_FAILED = "validation_failed"
    RETRYABLE_FAILURE = "retryable_failure"
    REPOSITORY_FAILURE = "repository_failure"
    VERSION_CONFLICT = "version_conflict"


class RagPipelineError(Exception):
    """携带稳定分类与 JSON 安全上下文的异常基类。"""

    code: ClassVar[ErrorCode]
    retryable: ClassVar[bool] = False

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, JsonValue] | None = None,
    ) -> None:
        if not message.strip():
            raise ValueError("error message must not be empty")
        super().__init__(message)
        self.message = message
        self.details: dict[str, JsonValue] = dict(details or {})

    def to_dict(self) -> dict[str, JsonValue]:
        """返回适合日志与报告的 JSON 安全表示。"""

        payload: dict[str, JsonValue] = {
            "code": self.code.value,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }
        return payload


class UnsupportedInputError(RagPipelineError):
    """输入类型或功能被明确判定为不支持。"""

    code = ErrorCode.UNSUPPORTED_INPUT


class ParseFailedError(RagPipelineError):
    """输入类型受支持，但无法被安全解析。"""

    code = ErrorCode.PARSE_FAILED


class ContractValidationError(RagPipelineError):
    """解析产物或外部产生的值违反了契约。"""

    code = ErrorCode.VALIDATION_FAILED


class RetryableFailureError(RagPipelineError):
    """可重试的临时依赖失败。"""

    code = ErrorCode.RETRYABLE_FAILURE
    retryable = True


class RepositoryError(RagPipelineError):
    """持久化驱动或事务边界发生失败。"""

    code = ErrorCode.REPOSITORY_FAILURE


class VersionConflictError(RagPipelineError):
    """发布请求基于的版本与当前生效版本不一致。"""

    code = ErrorCode.VERSION_CONFLICT
