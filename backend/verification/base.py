"""Core interfaces and schemas for RouteMind Phase 5 response verification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.verification.taxonomy import ResponseFailureCategory

VerificationStatus = Literal[
    "VERIFIED",
    "INVALID",
    "UNCERTAIN",
    "UNSUPPORTED",
    "ERROR",
]

VerificationMode = Literal[
    "none",
    "advisory",
    "verified",
    "strict",
]


class VerificationContext(BaseModel):
    """Everything available strictly at live inference time (no benchmark ground truth)."""

    query: str
    response_text: str
    system_prompt: Optional[str] = None
    source_text: Optional[str] = None
    task_hint: Optional[str] = None
    done_reason: Optional[str] = None
    max_output_tokens: Optional[int] = None
    predicted_confidence: Optional[float] = None
    expected_json_schema: Optional[dict[str, Any]] = None
    required_fields: list[str] = Field(default_factory=list)
    allowed_labels: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)
    allow_semantic_embedding_check: bool = False
    allow_isolated_code_exec: bool = False


class VerificationResult(BaseModel):
    """Structured verifier verdict separating format validity from semantic verification."""

    status: VerificationStatus
    method: str
    scope: str
    format_valid: Optional[bool] = None
    semantic_verified: bool = False
    passed: Optional[bool] = None  # True=VERIFIED, False=INVALID/ERROR, None=UNCERTAIN/UNSUPPORTED
    evidence: str
    failure_categories: list[ResponseFailureCategory] = Field(default_factory=list)
    verification_latency_ms: float = 0.0
    uncertainty: Optional[float] = None  # 0.0 (certain) .. 1.0 (unknown/uncertain)
    recovery_recommended: bool = False
    deterministic_answer: Optional[Any] = None
    details: dict[str, Any] = Field(default_factory=dict)


class BaseVerifier(ABC):
    """Base contract for independent deterministic or advisory response verifiers."""

    name: str = "base_verifier"

    @abstractmethod
    def supports(self, ctx: VerificationContext) -> bool:
        """Return True when this verifier applies to the supplied query/context."""

    @abstractmethod
    def verify(self, ctx: VerificationContext) -> VerificationResult:
        """Evaluate candidate response without using any benchmark ground-truth labels."""
