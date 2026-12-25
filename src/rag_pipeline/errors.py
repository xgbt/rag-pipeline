"""Structured error categories for pipeline boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import ClassVar

from pydantic import JsonValue


class ErrorCode(StrEnum):
    """Stable machine-readable error categories."""

    UNSUPPORTED_INPUT = "unsupported_input"
    PARSE_FAILED = "parse_failed"
    VALIDATION_FAILED = "validation_failed"
    RETRYABLE_FAILURE = "retryable_failure"


class RagPipelineError(Exception):
    """Base exception carrying a stable category and JSON-safe context."""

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
        """Return a JSON-safe representation suitable for logs and reports."""

        payload: dict[str, JsonValue] = {
            "code": self.code.value,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }
        return payload


class UnsupportedInputError(RagPipelineError):
    """The input type or feature is intentionally unsupported."""

    code = ErrorCode.UNSUPPORTED_INPUT


class ParseFailedError(RagPipelineError):
    """The input was supported but could not be parsed safely."""

    code = ErrorCode.PARSE_FAILED


class ContractValidationError(RagPipelineError):
    """A parsed or externally produced value violated its contract."""

    code = ErrorCode.VALIDATION_FAILED


class RetryableFailureError(RagPipelineError):
    """A transient dependency failure may succeed when retried."""

    code = ErrorCode.RETRYABLE_FAILURE
    retryable = True
