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


def _token_in_source(token: str, source: str) -> bool:
    """Exact token-boundary check (rejects substring collisions like INV-9042 inside INV-90420)."""
    tok = (token or "").strip()
    if not tok or not source:
        return False
    # If token contains alphanumeric boundary ends, use non-alnum/hyphen/underscore lookarounds
    return bool(
        re.search(
            rf"(?<![a-z0-9\-_]){re.escape(tok.lower())}(?![a-z0-9\-_])",
            source.lower(),
        )
    )


def _norm_field_name(name: str) -> str:
    n = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    for suffix in ("_number", "_num", "_id", "_code", "_value"):
        if n.endswith(suffix) and len(n) > len(suffix):
            n = n[: -len(suffix)]
    return n


def _extract_target_field_from_query(query: str) -> Optional[str]:
    m = re.search(
        r"(?:extract|find|identify|get|what\s+is)\s+(?:the\s+)?([a-z][a-z0-9_\-\s]{1,40}?)(?:\s+from\b|$|[.?!,:])",
        query or "",
        re.I,
    )
    if not m:
        return None
    raw_f = re.sub(r"\s+", "_", m.group(1).strip().lower()).strip("_")
    if raw_f in ("following", "text", "value", "entity", "answer", "item"):
        return None
    return raw_f


def _parse_source_field_codes(source: str) -> list[dict[str, Any]]:
    """Extract clause-level (field_base, code, negated) associations from source text."""
    entries: list[dict[str, Any]] = []
    clauses = re.split(r"[;\n\.]+", source or "")
    for clause in clauses:
        cl = clause.strip()
        if not cl:
            continue
        # Match `<field label> (is|is not|number|code|:|=)* <CODE>`
        pat = re.compile(
            r"\b([a-z][a-z\s_\-]{1,35}?)\s*(?:\bis\b|\bwas\b|:|#|=|\bnumber\b|\bid\b|\bcode\b)+\s*(?:(not)\s+)?([A-Z]{2,}-\d+(?:-[A-Z0-9]+)?|#[A-Z0-9\-]+)\b",
            re.I,
        )
        for m in pat.finditer(cl):
            field_raw = m.group(1).strip()
            neg_tok = m.group(2)
            code = m.group(3).upper()
            clause_prefix = cl[: m.start(3)].lower()
            is_neg = bool(neg_tok) or bool(
                re.search(r"\b(?:is\s+not|not|isn['’]t|no|never|excluding|except)\s*$", clause_prefix)
            )
            entries.append(
                {
                    "field_raw": field_raw.lower(),
                    "field_base": _norm_field_name(field_raw),
                    "code": code,
                    "negated": is_neg,
                }
            )
    return entries


def _resolve_target_field_candidates(
    target_base: str, source_pairs: list[dict[str, Any]]
) -> tuple[list[str], bool]:
    """Resolve candidate positive codes for target_base and flag ambiguous multi-qualifier matches.

    Returns (allowed_positive_codes, is_ambiguous).
    """
    if not target_base or not source_pairs:
        return [], False
    exact_pos: list[str] = list(
        dict.fromkeys(
            e["code"] for e in source_pairs if e["field_base"] == target_base and not e["negated"]
        )
    )
    qualified_pos: list[str] = list(
        dict.fromkeys(
            e["code"]
            for e in source_pairs
            if e["field_base"].endswith(f"_{target_base}") and not e["negated"]
        )
    )
    if exact_pos:
        # Unqualified exact match alongside competing qualified variants (or multiple exact values) is ambiguous
        if len(exact_pos) > 1 or (qualified_pos and set(qualified_pos) - set(exact_pos)):
            merged = list(dict.fromkeys([*exact_pos, *qualified_pos]))
            return merged, True
        return exact_pos, False
    if qualified_pos:
        if len(qualified_pos) > 1:
            return qualified_pos, True
        only_entry = next(
            e for e in source_pairs if e["field_base"].endswith(f"_{target_base}") and not e["negated"]
        )
        prefix = only_entry["field_base"][: -(len(target_base) + 1)]
        if prefix in ("previous", "old", "former", "prior", "cancelled", "expired", "deprecated"):
            return qualified_pos, True
        return qualified_pos, False
    return [], False


def _is_code_negated_in_source(code: str, source: str) -> bool:
    """Return True when source explicitly negates code without an overriding positive assertion."""
    has_neg = False
    has_pos = False
    for clause in re.split(r"[;\n\.]+", source or ""):
        if not _token_in_source(code, clause):
            continue
        c_low = clause.lower()
        pat_neg = re.compile(
            rf"\b(?:not|no|never|isn['’]t|wasn['’]t|aren['’]t|excluding|except)\s+(?:be\s+)?(?:the\s+)?{re.escape(code.lower())}(?![a-z0-9\-_])"
        )
        if pat_neg.search(c_low):
            has_neg = True
        else:
            has_pos = True
    return has_neg and not has_pos


_EXTRACTION_CANONICAL_WRAPPER_RE = re.compile(
    r"^(?:(?:the\s+)?(?:extracted\s+)?[a-z][a-z0-9_\s\-]{1,36}?(?:\s+(?:provided|found|extracted|listed))?\s*(?:is|equals|:)\s*(?:the\s+)?)?([A-Z]{2,}-\d+(?:-[A-Z0-9]+)?|#[A-Z0-9\-]+)\.?$",
    re.I,
)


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
        target_field_raw = _extract_target_field_from_query(ctx.query)
        target_base = _norm_field_name(target_field_raw or "")
        source_pairs = _parse_source_field_codes(source)

        # Reject negated extraction statements in model response (unless quoting exact non-negated source)
        if _NEGATION_RE.search(raw):
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="source_extraction_grounding",
                format_valid=True,
                semantic_verified=False,
                passed=False,
                evidence="Response contains negation in extraction output.",
                failure_categories=["semantic_inconsistency", "unsupported_extracted_info"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.1,
                recovery_recommended=True,
            )

        # Parse JSON dict carefully for field-name alignment + boundary grounding
        json_obj: Optional[dict[str, Any]] = None
        if raw.lstrip().startswith("{"):
            try:
                cand_obj = json.loads(raw)
                if isinstance(cand_obj, dict):
                    json_obj = cand_obj
            except Exception:
                json_obj = None

        kind = _expected_entity_kind(ctx.query)
        json_vals = _flatten_json_values(raw)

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

            # Enforce target-field JSON key match when query specifies field (e.g. rejects {"unrelated": "INV-9042"})
            if json_obj is not None and target_base:
                key_bases = {_norm_field_name(str(k)) for k in json_obj.keys()}
                req_bases = {_norm_field_name(f) for f in (ctx.required_fields or [])}
                if target_base not in key_bases and not (req_bases and req_bases.issubset(key_bases)):
                    return VerificationResult(
                        status="INVALID",
                        method=self.name,
                        scope="source_extraction_grounding",
                        format_valid=False,
                        semantic_verified=False,
                        passed=False,
                        evidence=f"JSON keys {list(json_obj.keys())} do not match requested target field '{target_field_raw}'.",
                        failure_categories=["missing_required_fields", "constraint_violation"],
                        verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        uncertainty=0.05,
                        recovery_recommended=True,
                    )

            ungrounded = [v for v in json_vals if not _token_in_source(v, source)]
            if ungrounded:
                return VerificationResult(
                    status="INVALID",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=False,
                    passed=False,
                    evidence=f"JSON extracted value(s) {ungrounded} not found with exact boundaries in source text.",
                    failure_categories=["unsupported_extracted_info"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.1,
                    recovery_recommended=True,
                    details={"ungrounded": ungrounded},
                )

            # Enforce source field association and non-negation for extracted identifier values
            for val in json_vals:
                if _is_code_negated_in_source(val, source):
                    return VerificationResult(
                        status="INVALID",
                        method=self.name,
                        scope="source_extraction_grounding",
                        format_valid=True,
                        semantic_verified=False,
                        passed=False,
                        evidence=f"Extracted value '{val}' is explicitly negated in source text.",
                        failure_categories=["semantic_inconsistency", "unsupported_extracted_info"],
                        verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        uncertainty=0.05,
                        recovery_recommended=True,
                    )
                if target_base and source_pairs:
                    target_pos, is_ambiguous = _resolve_target_field_candidates(target_base, source_pairs)
                    if is_ambiguous:
                        return VerificationResult(
                            status="UNCERTAIN",
                            method=self.name,
                            scope="source_extraction_grounding",
                            format_valid=True,
                            semantic_verified=False,
                            passed=None,
                            evidence=f"Ambiguous extraction target '{target_field_raw}': source contains multiple qualified candidates {target_pos}.",
                            failure_categories=["unsupported_extracted_info", "constraint_violation"],
                            verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                            uncertainty=0.5,
                            recovery_recommended=True,
                            details={"ambiguous_candidates": target_pos, "got": val},
                        )
                    if target_pos and val.upper() not in target_pos:
                        return VerificationResult(
                            status="INVALID",
                            method=self.name,
                            scope="source_extraction_grounding",
                            format_valid=True,
                            semantic_verified=False,
                            passed=False,
                            evidence=f"Value '{val}' belongs to a different source field; source associates '{target_field_raw}' with {target_pos}.",
                            failure_categories=["unsupported_extracted_info", "constraint_violation"],
                            verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                            uncertainty=0.05,
                            recovery_recommended=True,
                            details={"expected_for_field": target_pos, "got": val},
                        )
                    if not target_pos:
                        other_fields = [
                            e["field_base"]
                            for e in source_pairs
                            if e["code"] == val.upper() and e["field_base"] != target_base and not e["negated"]
                        ]
                        if other_fields:
                            return VerificationResult(
                                status="INVALID",
                                method=self.name,
                                scope="source_extraction_grounding",
                                format_valid=True,
                                semantic_verified=False,
                                passed=False,
                                evidence=f"Value '{val}' belongs to source field {other_fields}, not requested '{target_field_raw}'.",
                                failure_categories=["unsupported_extracted_info", "constraint_violation"],
                                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                                uncertainty=0.05,
                                recovery_recommended=True,
                                details={"other_fields": other_fields, "got": val},
                            )
                elif target_base and ctx.source_text is not None and not re.search(
                    rf"\b{re.escape(target_base)}\s+{re.escape(val)}\b", source, re.I
                ):
                    return VerificationResult(
                        status="UNCERTAIN",
                        method=self.name,
                        scope="source_extraction_grounding",
                        format_valid=True,
                        semantic_verified=False,
                        passed=None,
                        evidence=f"No explicit source field-to-value association found for '{target_field_raw}'.",
                        failure_categories=["unsupported_verification"],
                        verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        uncertainty=0.6,
                        recovery_recommended=True,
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
            if not _token_in_source(code, source):
                return VerificationResult(
                    status="INVALID",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=False,
                    passed=False,
                    evidence=f"Extracted identifier '{code}' was NOT found with exact token boundaries in supplied source text.",
                    failure_categories=["unsupported_extracted_info"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.05,
                    recovery_recommended=True,
                    details={"ungrounded": [code]},
                )
            if _is_code_negated_in_source(code, source):
                return VerificationResult(
                    status="INVALID",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=False,
                    passed=False,
                    evidence=f"Extracted identifier '{code}' is explicitly negated in supplied source text.",
                    failure_categories=["semantic_inconsistency", "unsupported_extracted_info"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.05,
                    recovery_recommended=True,
                    details={"negated_in_source": [code]},
                )
            if target_base and source_pairs:
                target_pos, is_ambiguous = _resolve_target_field_candidates(target_base, source_pairs)
                if is_ambiguous:
                    return VerificationResult(
                        status="UNCERTAIN",
                        method=self.name,
                        scope="source_extraction_grounding",
                        format_valid=True,
                        semantic_verified=False,
                        passed=None,
                        evidence=f"Ambiguous extraction target '{target_field_raw}': source contains multiple qualified candidates {target_pos}.",
                        failure_categories=["unsupported_extracted_info", "constraint_violation"],
                        verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        uncertainty=0.5,
                        recovery_recommended=True,
                        details={"ambiguous_candidates": target_pos, "got": code},
                    )
                if target_pos and code not in target_pos:
                    return VerificationResult(
                        status="INVALID",
                        method=self.name,
                        scope="source_extraction_grounding",
                        format_valid=True,
                        semantic_verified=False,
                        passed=False,
                        evidence=f"Identifier '{code}' belongs to another source field; '{target_field_raw}' maps to {target_pos}.",
                        failure_categories=["unsupported_extracted_info", "constraint_violation"],
                        verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                        uncertainty=0.05,
                        recovery_recommended=True,
                        details={"expected_for_field": target_pos, "got": code},
                    )
                if not target_pos:
                    other_fields = [
                        e["field_base"]
                        for e in source_pairs
                        if e["code"] == code and e["field_base"] != target_base and not e["negated"]
                    ]
                    if other_fields:
                        return VerificationResult(
                            status="INVALID",
                            method=self.name,
                            scope="source_extraction_grounding",
                            format_valid=True,
                            semantic_verified=False,
                            passed=False,
                            evidence=f"Identifier '{code}' is associated with field {other_fields}, not requested '{target_field_raw}'.",
                            failure_categories=["unsupported_extracted_info", "constraint_violation"],
                            verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                            uncertainty=0.05,
                            recovery_recommended=True,
                            details={"other_fields": other_fields, "got": code},
                        )
            elif target_base and ctx.source_text is not None and not re.search(
                rf"\b{re.escape(target_base)}\s+{re.escape(code)}\b", source, re.I
            ):
                return VerificationResult(
                    status="UNCERTAIN",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=False,
                    passed=None,
                    evidence=f"No explicit source field-to-value association found for '{target_field_raw}'.",
                    failure_categories=["unsupported_verification"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.6,
                    recovery_recommended=True,
                )

            # Restrict VERIFIED to canonical bare token or approved single-sentence field wrapper (RM-52)
            if "\n" in raw or not _EXTRACTION_CANONICAL_WRAPPER_RE.fullmatch(raw.strip()):
                return VerificationResult(
                    status="UNCERTAIN",
                    method=self.name,
                    scope="source_extraction_grounding",
                    format_valid=True,
                    semantic_verified=False,
                    passed=None,
                    evidence=f"Field '{code}' appears in source, but response contains unverified claims beyond canonical extraction grammar.",
                    failure_categories=["unsupported_verification"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.55,
                    recovery_recommended=False,
                    details={"matched_partial": [code]},
                )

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
        extra_codes = [c for c in _ID_CODE_RE.findall(raw.upper()) if not _token_in_source(c, source)]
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
            if _token_in_source(raw, source) or (norm in src_norm and _token_in_source(norm, src_norm)):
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
