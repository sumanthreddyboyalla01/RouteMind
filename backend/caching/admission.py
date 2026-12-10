"""Cache admission policy enforcing completion, verification, safety, and privacy boundaries."""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel

from backend.verification.base import VerificationResult

CACHE_POLICY_VERSION = "admission_v4"

# Secondary defense-in-depth patterns ONLY (never relied upon as a complete PII/PHI detector).
# Primary privacy protection enforces explicit caller opt-in (`allow_source_cache=True`) before any
# source_text/system_prompt/conversation_context or non-stateless response is cached.
_STATELESS_CACHE_SCOPES = frozenset(
    {"arithmetic", "arithmetic_exact", "structured_json_schema", "source_extraction_grounding"}
)

_SENSITIVE_PATTERNS = re.compile(
    r"(?:\b(?:password|passwd|secret|api[_\s]?key|bearer|ssn|social\s+security|credit\s+card|private\s+key|"
    r"my\s+account|confidential|token=|auth[_\s]?token|sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,})\b|"
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b|"
    r"\b\d{3}-\d{2}-\d{4}\b)",
    re.IGNORECASE,
)
_PERSONALIZED_PATTERNS = re.compile(
    r"\b(?:my\s+(?:name|email|phone|address|order|invoice|account|salary|age|birthday|ssn)|"
    r"for\s+me\s+personally|remember\s+that\s+i|about\s+me)\b",
    re.IGNORECASE,
)
_TEMPORAL_PATTERNS = re.compile(
    r"\b(?:most\s+recent|recent|latest|today|yesterday|tomorrow|current|currently|right\s+now|this\s+week|this\s+month|this\s+year|nowadays|up\s+to\s+date|real[\s\-]?time)\b",
    re.IGNORECASE,
)


class AdmissionDecision(BaseModel):
    """Explicit admission decision separating exact-cache and semantic-cache eligibility."""

    admit_exact_memory: bool
    admit_exact_persistent: bool
    admit_semantic: bool
    reason: str
    privacy_blocked: bool = False
    temporal_blocked: bool = False


class CacheAdmissionPolicy:
    """Enforces strict quality, verification, privacy, and non-fragility rules for response caching."""

    def __init__(
        self,
        persist_response_content: bool = False,
        semantic_cache_enabled: bool = False,
        allow_unverified_exact_cache: bool = False,
        allow_source_cache: bool = False,
    ) -> None:
        self.persist_response_content = bool(persist_response_content)
        self.semantic_cache_enabled = bool(semantic_cache_enabled)
        self.allow_unverified_exact_cache = bool(allow_unverified_exact_cache)
        self.allow_source_cache = bool(allow_source_cache)

    def evaluate(
        self,
        query: str,
        response_text: str,
        execution_status: str,
        done_reason: Optional[str],
        verification: Optional[VerificationResult],
        allow_cache_flag: bool = True,
        persist_opt_in_override: Optional[bool] = None,
        system_prompt: Optional[str] = None,
        source_text: Optional[str] = None,
        conversation_context: Optional[str] = None,
        semantic_enabled_override: Optional[bool] = None,
        source_cache_opt_in_override: Optional[bool] = None,
    ) -> AdmissionDecision:
        if not allow_cache_flag:
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                reason="caller_disabled_caching",
            )
        if execution_status != "completed":
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                reason=f"incomplete_or_failed_execution:{execution_status}",
            )
        if done_reason == "length":
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                reason="truncated_generation",
            )
        if not response_text.strip():
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                reason="empty_response",
            )
        if verification is not None and verification.status in ("INVALID", "ERROR"):
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                reason=f"verification_failed:{verification.status}",
            )

        all_texts = [query or "", response_text or "", system_prompt or "", source_text or "", conversation_context or ""]
        sensitive = any(_SENSITIVE_PATTERNS.search(t) for t in all_texts if t)
        personalized = any(_PERSONALIZED_PATTERNS.search(t) for t in all_texts if t)
        if sensitive or personalized:
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                privacy_blocked=True,
                reason="sensitive_or_confidential_content" if sensitive else "personalized_private_content",
            )

        temporal = bool(_TEMPORAL_PATTERNS.search(query or "") or _TEMPORAL_PATTERNS.search(source_text or ""))
        if temporal:
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                temporal_blocked=True,
                reason="temporal_or_dynamic_query",
            )

        persist_allowed = (
            self.persist_response_content
            if persist_opt_in_override is None
            else bool(persist_opt_in_override)
        )

        # Exact caching requires completion & explicit verification when allow_unverified_exact_cache=False
        if not self.allow_unverified_exact_cache and (
            verification is None or verification.status != "VERIFIED"
        ):
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                reason="exact_cache_requires_verified_response",
            )

        # Primary privacy guard: require explicit source_cache_opt_in before caching any context-bearing
        # or non-stateless response (defense-in-depth PII regexes above cannot catch all entity/PHI forms).
        has_context = bool(
            (source_text or "").strip()
            or (system_prompt or "").strip()
            or (conversation_context or "").strip()
        )
        stateless_scope = verification is not None and verification.scope in _STATELESS_CACHE_SCOPES
        source_opt_in = (
            self.allow_source_cache
            if source_cache_opt_in_override is None
            else bool(source_cache_opt_in_override)
        )
        if (has_context or not stateless_scope) and not source_opt_in:
            return AdmissionDecision(
                admit_exact_memory=False,
                admit_exact_persistent=False,
                admit_semantic=False,
                reason="source_or_stateful_context_requires_explicit_cache_opt_in",
            )

        sem_enabled = (
            self.semantic_cache_enabled
            if semantic_enabled_override is None
            else bool(semantic_enabled_override)
        )
        # Semantic cache is STRICTLY gated: disabled unless enabled, non-temporal, & VERIFIED!
        admit_sem = False
        sem_reason = "exact_cache_admitted"
        if not sem_enabled:
            sem_reason = "exact_admitted_semantic_disabled"
        elif verification is None or verification.status != "VERIFIED":
            sem_reason = (
                "exact_admitted_semantic_blocked_unverified_scope:"
                f"{verification.scope if verification else 'none'}"
            )
        else:
            admit_sem = True
            sem_reason = "admitted_exact_and_verified_semantic"

        return AdmissionDecision(
            admit_exact_memory=True,
            admit_exact_persistent=persist_allowed,
            admit_semantic=admit_sem,
            temporal_blocked=temporal,
            reason=sem_reason,
        )
