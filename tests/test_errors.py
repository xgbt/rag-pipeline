from __future__ import annotations

import json

import pytest

from rag_pipeline.errors import (
    ContractValidationError,
    ErrorCode,
    ParseFailedError,
    RepositoryError,
    RetryableFailureError,
    UnsupportedInputError,
    VersionConflictError,
)


@pytest.mark.parametrize(
    ("error", "code", "retryable"),
    [
        (
            UnsupportedInputError("unsupported extension", details={"extension": ".xls"}),
            ErrorCode.UNSUPPORTED_INPUT,
            False,
        ),
        (ParseFailedError("damaged pdf"), ErrorCode.PARSE_FAILED, False),
        (ContractValidationError("bad vector"), ErrorCode.VALIDATION_FAILED, False),
        (RetryableFailureError("rate limited"), ErrorCode.RETRYABLE_FAILURE, True),
        (RepositoryError("database unavailable"), ErrorCode.REPOSITORY_FAILURE, False),
        (VersionConflictError("stale base version"), ErrorCode.VERSION_CONFLICT, False),
    ],
)
def test_error_categories_serialize_for_logs(
    error: UnsupportedInputError
    | ParseFailedError
    | ContractValidationError
    | RetryableFailureError
    | RepositoryError
    | VersionConflictError,
    code: ErrorCode,
    retryable: bool,
) -> None:
    payload = error.to_dict()

    assert payload["code"] == code.value
    assert payload["retryable"] is retryable
    assert json.loads(json.dumps(payload)) == payload


@pytest.mark.parametrize(
    "error_type",
    [
        UnsupportedInputError,
        ParseFailedError,
        ContractValidationError,
        RetryableFailureError,
        RepositoryError,
        VersionConflictError,
    ],
)
def test_errors_reject_blank_messages(
    error_type: type[
        UnsupportedInputError
        | ParseFailedError
        | ContractValidationError
        | RetryableFailureError
        | RepositoryError
        | VersionConflictError
    ],
) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        error_type("   ")
