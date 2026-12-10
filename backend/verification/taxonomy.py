"""Response verification failure taxonomy for RouteMind Phase 5."""

from __future__ import annotations

from typing import Literal

ResponseFailureCategory = Literal[
    # Response & semantic / structural failures
    "empty_response",
    "formatting_violation",
    "invalid_json",
    "missing_required_fields",
    "invalid_numerical_answer",
    "constraint_violation",
    "unsupported_extracted_info",
    "repetition",
    "truncation",
    "syntax_error",
    "semantic_inconsistency",
    "unsupported_verification",
    "unverified_factual_statement",
    # Operational / safety / model uncertainty failures
    "low_predicted_confidence",
    "resource_exhaustion",
    "runtime_failure",
    "timeout",
]

OPERATIONAL_FAILURE_CATEGORIES: frozenset[str] = frozenset(
    {
        "low_predicted_confidence",
        "resource_exhaustion",
        "runtime_failure",
        "timeout",
    }
)

RECOVERABLE_RESPONSE_FAILURES: frozenset[str] = frozenset(
    {
        "empty_response",
        "formatting_violation",
        "invalid_json",
        "missing_required_fields",
        "invalid_numerical_answer",
        "constraint_violation",
        "unsupported_extracted_info",
        "repetition",
        "truncation",
        "syntax_error",
        "semantic_inconsistency",
    }
)


def classify_failure_origins(categories: list[str]) -> dict[str, list[str]]:
    """Separate operational/runtime failures from response/verification failures."""
    operational = [c for c in categories if c in OPERATIONAL_FAILURE_CATEGORIES]
    response = [c for c in categories if c not in OPERATIONAL_FAILURE_CATEGORIES]
    return {"operational": operational, "response": response}
