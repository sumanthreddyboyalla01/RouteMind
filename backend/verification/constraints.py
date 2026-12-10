"""Deterministic constraint-satisfaction, classification-label, and static code syntax verifiers."""

from __future__ import annotations

import ast
import re
import time
from typing import Any

from backend.evaluation.evaluator import _normalize_text, _strip_code_fence
from backend.verification.base import BaseVerifier, VerificationContext, VerificationResult
from backend.verification.taxonomy import ResponseFailureCategory


def _parse_allowed_labels_from_query(query: str) -> list[str]:
    q_low = query.lower()
    if "true or false" in q_low:
        return ["true", "false"]
    if "yes or no" in q_low:
        return ["yes", "no"]
    if "entailment" in q_low and "contradiction" in q_low:
        return ["entailment", "neutral", "contradiction"]
    m = re.search(
        r"(?:classify\s+(?:the\s+\w+\s+)?as|labels?\s*[:\-]|choose\s+(?:only\s+)?(?:one|from)\s*[:\-]?)\s*([^\n.?!]+)",
        query,
        re.I,
    )
    if not m:
        return []
    frag = m.group(1)
    parts = [p.strip(" '\"`.,:") for p in re.split(r",|\bor\b|/", frag) if p.strip()]
    clean = [p.lower() for p in parts if 1 <= len(p) <= 24 and not p.lower().startswith("the ")]
    return list(dict.fromkeys(clean))


class ClassificationLabelVerifier(BaseVerifier):
    """Validates allowed classification labels without claiming semantic truth."""

    name = "classification_label_verifier"

    def supports(self, ctx: VerificationContext) -> bool:
        return bool(ctx.allowed_labels) or bool(_parse_allowed_labels_from_query(ctx.query))

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        labels = [l.lower().strip() for l in ctx.allowed_labels] or _parse_allowed_labels_from_query(ctx.query)
        norm = _normalize_text(ctx.response_text)
        matched = [
            lbl
            for lbl in labels
            if norm == lbl or re.search(rf"\b{re.escape(lbl)}\b", norm)
        ]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        if len(matched) == 1:
            return VerificationResult(
                status="UNCERTAIN",
                method=self.name,
                scope="classification_label_valid_only",
                format_valid=True,
                semantic_verified=False,
                passed=None,
                evidence=f"Label '{matched[0]}' is in allowed set {labels}; semantic correctness is unknown without ground truth.",
                failure_categories=["unverified_factual_statement"],
                verification_latency_ms=lat_ms,
                uncertainty=0.5,
                recovery_recommended=False,
                details={"matched_label": matched[0], "allowed_labels": labels},
            )
        reason = (
            f"Ambiguous classification output matching multiple labels {matched}"
            if len(matched) > 1
            else f"Response did not match any allowed label in {labels}"
        )
        return VerificationResult(
            status="INVALID",
            method=self.name,
            scope="classification_label_valid_only",
            format_valid=False,
            semantic_verified=False,
            passed=False,
            evidence=reason,
            failure_categories=["formatting_violation"],
            verification_latency_ms=lat_ms,
            uncertainty=0.05,
            recovery_recommended=True,
            details={"matched": matched, "allowed_labels": labels},
        )


class ConstraintSatisfactionVerifier(BaseVerifier):
    """Checks explicit numerical, list, inclusion/exclusion, and range constraints deterministically."""

    name = "constraint_satisfaction_verifier"

    def _has_prompt_constraints(self, query: str) -> bool:
        q = query.lower()
        return any(
            kw in q
            for kw in (
                "ascending order",
                "descending order",
                "must include",
                "must not contain",
                "distinct ",
                "between ",
                "sum to ",
                "sum equals ",
            )
        )

    def supports(self, ctx: VerificationContext) -> bool:
        return bool(ctx.constraints) or self._has_prompt_constraints(ctx.query)

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        failures: list[ResponseFailureCategory] = []
        notes: list[str] = []
        checks_run = 0

        text = ctx.response_text.strip()
        q_low = ctx.query.lower()

        # Check explicit numeric constraints extracted from response
        nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]

        if "ascending order" in q_low:
            checks_run += 1
            if len(nums) < 2 or nums != sorted(nums):
                failures.append("constraint_violation")
                notes.append(f"Expected numbers in ascending order, got {nums}.")
        if "descending order" in q_low:
            checks_run += 1
            if len(nums) < 2 or nums != sorted(nums, reverse=True):
                failures.append("constraint_violation")
                notes.append(f"Expected numbers in descending order, got {nums}.")

        m_sum = re.search(r"sum\s+(?:to|equals?)\s+(-?\d+(?:\.\d+)?)", q_low)
        if m_sum:
            checks_run += 1
            target = float(m_sum.group(1))
            if not nums or abs(sum(nums) - target) > 1e-4:
                failures.append("constraint_violation")
                notes.append(f"Numbers {nums} sum to {sum(nums) if nums else 0}, expected {target}.")

        m_rng = re.search(r"between\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)", q_low)
        if m_rng and not ctx.expected_json_schema:
            lo, hi = float(m_rng.group(1)), float(m_rng.group(2))
            if lo <= hi:
                checks_run += 1
                if not nums or any(n < lo or n > hi for n in nums):
                    failures.append("constraint_violation")
                    notes.append(f"Values {nums} violate range [{lo}, {hi}].")

        if "distinct" in q_low and ("number" in q_low or "integer" in q_low):
            checks_run += 1
            if len(nums) < 2 or len(nums) != len(set(nums)):
                failures.append("constraint_violation")
                notes.append(f"Expected distinct numbers, got {nums}.")

        # Caller-provided constraint checks
        if "min_words" in ctx.constraints:
            checks_run += 1
            if len(text.split()) < int(ctx.constraints["min_words"]):
                failures.append("constraint_violation")
                notes.append("Response below min_words constraint.")
        if "max_words" in ctx.constraints:
            checks_run += 1
            if len(text.split()) > int(ctx.constraints["max_words"]):
                failures.append("constraint_violation")
                notes.append("Response exceeded max_words constraint.")
        for req_tok in ctx.constraints.get("must_include", []):
            checks_run += 1
            if str(req_tok).lower() not in text.lower():
                failures.append("constraint_violation")
                notes.append(f"Missing required token '{req_tok}'.")
        for ban_tok in ctx.constraints.get("must_exclude", []):
            checks_run += 1
            if str(ban_tok).lower() in text.lower():
                failures.append("constraint_violation")
                notes.append(f"Contains forbidden token '{ban_tok}'.")

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if failures:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="constraint_check",
                format_valid=True,
                semantic_verified=False,
                passed=False,
                evidence=" | ".join(notes),
                failure_categories=list(dict.fromkeys(failures)),
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
            )

        if checks_run > 0:
            return VerificationResult(
                status="VERIFIED",
                method=self.name,
                scope="constraint_check",
                format_valid=True,
                semantic_verified=True,
                passed=True,
                evidence=f"Satisfied {checks_run} deterministic constraint check(s).",
                failure_categories=[],
                verification_latency_ms=lat_ms,
                uncertainty=0.1,
                recovery_recommended=False,
            )

        return VerificationResult(
            status="UNSUPPORTED",
            method=self.name,
            scope="constraint_check",
            format_valid=None,
            semantic_verified=False,
            passed=None,
            evidence="No parseable constraints could be verified deterministically.",
            failure_categories=["unsupported_verification"],
            verification_latency_ms=lat_ms,
            uncertainty=1.0,
        )


class CodeSyntaxVerifier(BaseVerifier):
    """Static Python AST syntax & function signature verifier (NEVER executes generated code)."""

    name = "code_ast_syntax_verifier"

    def supports(self, ctx: VerificationContext) -> bool:
        q = ctx.query.lower()
        return (
            ctx.task_hint == "basic_coding"
            or "python function" in q
            or "write a function" in q
            or bool(re.search(r"\bdef\s+[a-zA-Z_][a-zA-Z0-9_]*\b", ctx.query))
        )

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        code, _ = _strip_code_fence(ctx.response_text)
        m_fence = re.search(r"```(?:python|py)?\s*\n(.*?)\n```", ctx.response_text, re.DOTALL | re.I)
        if m_fence:
            code = m_fence.group(1).strip()

        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="syntax_only_not_functional",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=f"Python syntax error at line {exc.lineno}: {exc.msg}",
                failure_categories=["syntax_error"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.0,
                recovery_recommended=True,
            )

        m_def = re.search(r"(?:function\s+named|named|def|function)\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?", ctx.query)
        defined_funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        if m_def:
            exp_name = m_def.group(1)
            if exp_name not in ("a", "the", "that", "which", "named", "called") and exp_name not in defined_funcs:
                return VerificationResult(
                    status="INVALID",
                    method=self.name,
                    scope="syntax_only_not_functional",
                    format_valid=False,
                    semantic_verified=False,
                    passed=False,
                    evidence=f"Expected function '{exp_name}', found definitions {defined_funcs}.",
                    failure_categories=["missing_required_fields"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=0.1,
                    recovery_recommended=True,
                )

        # Static syntax valid -> NEVER mark functional correctness verified without isolated sandbox!
        return VerificationResult(
            status="UNCERTAIN",
            method=self.name,
            scope="syntax_only_not_functional",
            format_valid=True,
            semantic_verified=False,
            passed=None,
            evidence=(
                f"Static Python AST syntax valid (functions={defined_funcs}); functional correctness "
                "not verified without isolated sandbox execution."
            ),
            failure_categories=["unsupported_verification"],
            verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
            uncertainty=0.45,
            recovery_recommended=False,
            details={"defined_functions": defined_funcs, "executed": False},
        )
