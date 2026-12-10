"""Source-grounded information extraction verifier (checks grounding, not world truth)."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from backend.evaluation.evaluator import _normalize_text, _strip_code_fence
from backend.verification.base import BaseVerifier, VerificationContext, VerificationResult
from backend.verification.taxonomy import ResponseFailureCategory

_SOURCE_MARKERS = re.compile(
    r"(?:text|passage|context|document|email|record|note|receipt|invoice)\s*[:\-]\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_ID_CODE_RE = re.compile(r"\b[A-Z]{2,}-\d+(?:-[A-Z0-9]+)?\b|#[A-Z0-9\-]+\b")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|neither|none|missing|cannot|can't|doesn't|isn't|invalid)\b",
    re.IGNORECASE,
)


def extract_source_text_from_context(ctx: VerificationContext) -> Optional[str]:
    """Return supplied source passage if provided explicitly or embedded after extraction markers."""
    if ctx.source_text and ctx.source_text.strip():
        return ctx.source_text.strip()
    m = _SOURCE_MARKERS.search(ctx.query)
    if m and len(m.group(1).strip()) >= 4:
        return m.group(1).strip()
    if "extract" in ctx.query.lower() or "find the" in ctx.query.lower() or "identify the" in ctx.query.lower():
        quoted = re.findall(r"[\"']([^\"']{4,})[\"']", ctx.query)
        if quoted:
            return " ".join(quoted)
        m2 = re.search(r"\bfrom\s+(.+)$", ctx.query, re.IGNORECASE | re.DOTALL)
        if m2 and len(m2.group(1).strip()) >= 4:
            return m2.group(1).strip()
    return None


def _expected_entity_kind(query: str) -> str:
    q = query.lower()
    if any(k in q for k in ("invoice", "order id", "order code", "ticket", "reference code", "code")):
        return "identifier_code"
    if any(k in q for k in ("city", "person", "name", "vendor", "company", "port", "amount", "date", "email")):
        return "general_entity"
    return "unsupported_entity"


def _flatten_json_values(response_text: str) -> Optional[list[str]]:
    stripped, _ = _strip_code_fence(response_text)
    try:
        obj: Any = json.loads(stripped)
        if isinstance(obj, dict):
            vals = [str(v).strip() for v in obj.values() if v is not None and not isinstance(v, bool)]
            return [v for v in vals if v]
        if isinstance(obj, list):
            return [str(v).strip() for v in obj if v is not None and str(v).strip()]
    except Exception:
        return None
    return None


class ExtractionVerifier(BaseVerifier):
    """Conservative source-grounding extraction verifier (never equates source grounding with world truth)."""

    name = "source_extraction_verifier"

    def supports(self, ctx: VerificationContext) -> bool:
        q_low = ctx.query.lower()
        has_verb = any(k in q_low for k in ("extract", "find the", "identify the", "what is the"))
        has_src = extract_source_text_from_context(ctx) is not None
        return (has_verb and has_src) or ctx.task_hint == "information_extraction"

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        source = extract_source_text_from_context(ctx)
        if not source:
            return VerificationResult(
                status="UNSUPPORTED",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=None,
                semantic_verified=False,
                passed=None,
                evidence="No supplied source text found to verify extraction grounding.",
                failure_categories=["unsupported_verification"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=1.0,
            )

        raw = ctx.response_text.strip()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        if not raw:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence="Response is empty; no extracted entity provided.",
                failure_categories=["empty_response"],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
            )

        src_norm = _normalize_text(source)
        src_compact = re.sub(r"[\s,]+", " ", source.lower())
        kind = _expected_entity_kind(ctx.query)
        json_vals = _flatten_json_values(raw)

        # Reject negated extraction outputs (e.g. "The invoice number is NOT INV-9042.") unless source itself negates it
        if _NEGATION_RE.search(raw) and not _NEGATION_RE.search(source):
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=True,
                semantic_verified=False,
                passed=False,
                evidence="Response contains negation contradicting supplied source extraction.",
                failure_categories=["semantic_inconsistency", "unsupported_extracted_info"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.1,
                recovery_recommended=True,
            )

        # Path 1: Structured JSON extraction values
        if json_vals is not None:
            if not json_vals:
                return VerificationResult(
                    status="INVALID",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=False,
                    semantic_verified=False,
                    passed=False,
                    evidence="JSON extraction object/list contained no extractable values.",
                    failure_categories=["missing_required_fields"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.05,
                    recovery_recommended=True,
                )
            ungrounded = [
                v for v in json_vals if (_normalize_text(v) not in src_norm and v.lower() not in src_compact)
            ]
            if ungrounded:
                return VerificationResult(
                    status="INVALID",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=False,
                    passed=False,
                    evidence=f"JSON extracted value(s) {ungrounded} not found in source text.",
                    failure_categories=["unsupported_extracted_info"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.1,
                    recovery_recommended=True,
                    details={"ungrounded": ungrounded},
                )
            return VerificationResult(
                status="VERIFIED",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=True,
                semantic_verified=True,
                passed=True,
                evidence=f"JSON extracted values {json_vals} grounded in supplied source text.",
                failure_categories=[],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.1,
                recovery_recommended=False,
                details={"matched": json_vals},
            )

        # Path 2: Conservative invoice / ID code extraction (handles wrapped prose safely!)
        if kind == "identifier_code":
            # Detect structured alphanumeric codes case-sensitively first, then alphanumeric-with-digits fallback
            codes = list(dict.fromkeys(c.upper() for c in _ID_CODE_RE.findall(raw.upper())))
            if not codes:
                digit_toks = [t for t in re.findall(r"\b[A-Z0-9\-]{2,}\b", raw.upper()) if any(ch.isdigit() for ch in t)]
                codes = list(dict.fromkeys(digit_toks))
            if not codes:
                return VerificationResult(
                    status="INVALID",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=False,
                    semantic_verified=False,
                    passed=False,
                    evidence="Expected an identifier containing digits, but none was extracted.",
                    failure_categories=["missing_required_fields"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.05,
                    recovery_recommended=True,
                )
            if len(codes) > 1:
                return VerificationResult(
                    status="INVALID",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=False,
                    passed=False,
                    evidence=f"Conflicting/multiple identifiers emitted: {codes}. Expected one grounded identifier.",
                    failure_categories=["unsupported_extracted_info", "constraint_violation"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.05,
                    recovery_recommended=True,
                    details={"conflicting_codes": codes},
                )
            code = codes[0]
            if code.lower() in src_compact:
                return VerificationResult(
                    status="VERIFIED",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=True,
                    passed=True,
                    evidence=f"Extracted identifier '{code}' verified grounded in supplied source text (source support, not external world truth).",
                    failure_categories=[],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.1,
                    recovery_recommended=False,
                    details={"matched": [code]},
                )
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=True,
                semantic_verified=False,
                passed=False,
                evidence=f"Extracted identifier '{code}' was NOT found in supplied source text.",
                failure_categories=["unsupported_extracted_info"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.05,
                recovery_recommended=True,
                details={"ungrounded": [code]},
            )

        # Path 3: General short extraction vs verbose/unsupported entity prose
        norm = _normalize_text(raw)
        if not norm:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence="Extraction output normalized to empty.",
                failure_categories=["empty_response"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.0,
                recovery_recommended=True,
            )

        # Detect any ungrounded codes or numbers even in general extraction prose
        extra_codes = [c for c in _ID_CODE_RE.findall(raw.upper()) if c.lower() not in src_compact]
        if extra_codes:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=True,
                semantic_verified=False,
                passed=False,
                evidence=f"Response introduces ungrounded identifier(s) {extra_codes} absent from source.",
                failure_categories=["unsupported_extracted_info"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.1,
                recovery_recommended=True,
            )

        if len(norm.split()) <= 6:
            if (norm in src_norm) or (raw.lower() in src_compact):
                return VerificationResult(
                    status="VERIFIED",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=True,
                    passed=True,
                    evidence=f"Extracted value '{raw}' verified grounded in supplied source text.",
                    failure_categories=[],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.15,
                    recovery_recommended=False,
                    details={"matched": [raw]},
                )
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=True,
                semantic_verified=False,
                passed=False,
                evidence=f"Extracted value '{raw}' was NOT found in supplied source text.",
                failure_categories=["unsupported_extracted_info"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.1,
                recovery_recommended=True,
                details={"ungrounded": [raw]},
            )

        # Unsupported or verbose prose extraction without exact entity recognizer -> UNCERTAIN
        return VerificationResult(
            status="UNCERTAIN",
            method=self.name,
            scope="source_extraction_unsupported_entity",
            format_valid=True,
            semantic_verified=False,
            passed=None,
            evidence="Conversational prose extraction over unpinned/unsupported entity type cannot be deterministically verified.",
            failure_categories=["unsupported_verification"],
            verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
            uncertainty=0.65,
            recovery_recommended=False,
        )
