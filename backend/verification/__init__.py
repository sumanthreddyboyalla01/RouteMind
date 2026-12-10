"""Modular Phase 5 response verification framework."""

from backend.verification.arithmetic import ArithmeticVerifier, extract_verifiable_arithmetic, safe_eval_arithmetic_expr
from backend.verification.base import (
    BaseVerifier,
    VerificationContext,
    VerificationMode,
    VerificationResult,
    VerificationStatus,
)
from backend.verification.constraints import (
    ClassificationLabelVerifier,
    CodeSyntaxVerifier,
    ConstraintSatisfactionVerifier,
)
from backend.verification.engine import VerificationEngine, VerificationPolicyConfig
from backend.verification.extraction import ExtractionVerifier, extract_source_text_from_context
from backend.verification.general import GeneralResponseVerifier
from backend.verification.registry import VerificationRegistry
from backend.verification.semantic import SemanticGroundingVerifier
from backend.verification.structured_json import StructuredJsonVerifier
from backend.verification.taxonomy import (
    OPERATIONAL_FAILURE_CATEGORIES,
    RECOVERABLE_RESPONSE_FAILURES,
    ResponseFailureCategory,
    classify_failure_origins,
)

__all__ = [
    "ArithmeticVerifier",
    "BaseVerifier",
    "ClassificationLabelVerifier",
    "CodeSyntaxVerifier",
    "ConstraintSatisfactionVerifier",
    "ExtractionVerifier",
    "GeneralResponseVerifier",
    "OPERATIONAL_FAILURE_CATEGORIES",
    "RECOVERABLE_RESPONSE_FAILURES",
    "ResponseFailureCategory",
    "SemanticGroundingVerifier",
    "StructuredJsonVerifier",
    "VerificationContext",
    "VerificationEngine",
    "VerificationMode",
    "VerificationPolicyConfig",
    "VerificationRegistry",
    "VerificationResult",
    "VerificationStatus",
    "classify_failure_origins",
    "extract_source_text_from_context",
    "extract_verifiable_arithmetic",
    "safe_eval_arithmetic_expr",
]
