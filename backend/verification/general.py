"""General structural, truncation, corruption, repetition, and format-constraint checks."""

from __future__ import annotations

import re
import time
from collections import Counter

from backend.verification.base import BaseVerifier, VerificationContext, VerificationResult
from backend.verification.taxonomy import ResponseFailureCategory


def _detect_repetition(text: str) -> Optional[str]:
    """Detect repetitive word n-grams or repeated non-trivial lines."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8]
    if len(lines) >= 3:
        counts = Counter(lines)
        most, freq = counts.most_common(1)[0]
        if freq >= 3:
            return f"Line repeated {freq} times: {most[:60]!r}"
    words = re.findall(r"\S+", text.lower())
    if len(words) >= 16:
        ngrams = [" ".join(words[i : i + 4]) for i in range(len(words) - 3)]
        counts = Counter(ngrams)
        most, freq = counts.most_common(1)[0]
        if freq >= 4:
            return f"4-gram repeated {freq} times: {most!r}"
    return None


def _detect_truncation(ctx: VerificationContext) -> Optional[str]:
    txt = ctx.response_text.strip()
    if not txt:
        return None
    if ctx.done_reason == "length":
        return "Generation ended with done_reason='length' (output token limit reached)."
    if txt.count("```") % 2 == 1:
        return "Unclosed markdown code fence indicates truncated generation."
    if txt.lstrip().startswith("{") and not txt.rstrip().endswith("}"):
        return "Unclosed JSON brace indicates incomplete structured generation."
    return None


def _check_corruption(text: str) -> Optional[str]:
    if not text.strip():
        return "Empty or whitespace-only response."
    ctrl = sum(1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
    if ctrl > 0:
        return f"Contains {ctrl} non-printable control character(s)."
    if "\ufffd" in text:
        return "Contains Unicode replacement character U+FFFD indicating decoding corruption."
    return None


def _check_explicit_format_constraints(ctx: VerificationContext) -> list[str]:
    issues: list[str] = []
    q = ctx.query.lower()
    txt = ctx.response_text.strip()
    if not txt:
        return issues

    if ("only the number" in q or "number only" in q) and re.search(r"[a-zA-Z]{4,}", txt):
        issues.append("Requested numeric-only output, but response contains prose text.")
    if ("one word" in q or "single word" in q) and len(txt.split()) > 3:
        issues.append(f"Requested single word, got {len(txt.split())} tokens.")
    if "no explanation" in q or "without explanation" in q:
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        if len(lines) > 3 or len(txt.split()) > 35:
            issues.append("Prompt prohibited explanation, but response is multi-line/verbose.")
    return issues


class GeneralResponseVerifier(BaseVerifier):
    """Detects empty, truncated, corrupted, repetitive, or format-violating outputs.

    Note: Passing general checks produces UNCERTAIN (format_only_not_factual), never VERIFIED,
    so general prose answers are never falsely marked factually verified.
    """

    name = "general_response_verifier"

    def supports(self, ctx: VerificationContext) -> bool:
        return True

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        failures: list[ResponseFailureCategory] = []
        notes: list[str] = []

        corrupt = _check_corruption(ctx.response_text)
        if corrupt:
            if not ctx.response_text.strip():
                failures.append("empty_response")
            else:
                failures.append("formatting_violation")
            notes.append(corrupt)

        trunc = _detect_truncation(ctx)
        if trunc:
            failures.append("truncation")
            notes.append(trunc)

        rep = _detect_repetition(ctx.response_text)
        if rep:
            failures.append("repetition")
            notes.append(rep)

        fmt_issues = _check_explicit_format_constraints(ctx)
        if fmt_issues:
            failures.append("formatting_violation")
            notes.extend(fmt_issues)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if failures:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="format_only_not_factual",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=" | ".join(notes),
                failure_categories=list(dict.fromkeys(failures)),
                verification_latency_ms=lat_ms,
                uncertainty=0.05,
                recovery_recommended=True,
            )

        return VerificationResult(
            status="UNCERTAIN",
            method=self.name,
            scope="format_only_not_factual",
            format_valid=True,
            semantic_verified=False,
            passed=None,
            evidence="Passed structural/corruption/truncation checks; factual truth not independently verified.",
            failure_categories=["unverified_factual_statement"],
            verification_latency_ms=lat_ms,
            uncertainty=0.6,
            recovery_recommended=False,
        )
