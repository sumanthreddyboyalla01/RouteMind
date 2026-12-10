"""Verifier registry mapping task contexts to applicable Phase 5 verifiers."""

from __future__ import annotations

from typing import Optional

from backend.verification.arithmetic import ArithmeticVerifier
from backend.verification.base import BaseVerifier, VerificationContext
from backend.verification.constraints import (
    ClassificationLabelVerifier,
    CodeSyntaxVerifier,
    ConstraintSatisfactionVerifier,
)
from backend.verification.extraction import ExtractionVerifier
from backend.verification.semantic import SemanticGroundingVerifier
from backend.verification.structured_json import StructuredJsonVerifier


class VerificationRegistry:
    """Ordered collection of domain verifiers."""

    def __init__(self, verifiers: Optional[list[BaseVerifier]] = None) -> None:
        self._verifiers: list[BaseVerifier] = list(verifiers) if verifiers is not None else []

    def register(self, verifier: BaseVerifier) -> None:
        self._verifiers.append(verifier)

    def get_applicable(self, ctx: VerificationContext) -> list[BaseVerifier]:
        return [v for v in self._verifiers if v.supports(ctx)]

    @classmethod
    def default(
        cls,
        arithmetic_tolerance: float = 1e-4,
        embedding_provider: Optional[object] = None,
    ) -> "VerificationRegistry":
        return cls(
            [
                ArithmeticVerifier(tolerance=arithmetic_tolerance),
                StructuredJsonVerifier(),
                ExtractionVerifier(),
                ConstraintSatisfactionVerifier(),
                ClassificationLabelVerifier(),
                CodeSyntaxVerifier(),
                SemanticGroundingVerifier(embedding_provider=embedding_provider),
            ]
        )
