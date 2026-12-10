"""Deterministic constraint-satisfaction, classification-label, and static code syntax verifiers."""

from __future__ import annotations

from collections import Counter
import ast
import math
import re
import time
from typing import Any, Optional

from backend.evaluation.evaluator import _normalize_text, _strip_code_fence
from backend.verification.base import BaseVerifier, VerificationContext, VerificationResult
from backend.verification.taxonomy import ResponseFailureCategory

_NEGATION_IN_CONSTRAINT_RE = re.compile(
    r"\b(?:not|never|no\s+answers?|no\s+solutions?|neither|nor|isn['’]t|aren['’]t|wasn['’]t|cannot|can['’]t|won['’]t|wrong|incorrect|impossible)\b",
    re.I,
)
_OPEN_FACTUAL_PROMPT_RE = re.compile(
    r"\b(?:tell\s+me|what\s+is\s+the|who\s+is|where\s+is|when\s+did|why\s+did|capital\s+of|explain|summarize|describe)\b",
    re.I,
)
_SUPPORTED_CONSTRAINT_KEYS = frozenset(
    {
        "min_words",
        "max_words",
        "must_include",
        "must_exclude",
        "expected_values",
        "exact_count",
        "sort_order",
        "approximate_tolerance",
    }
)


def validate_constraints_dict(constraints: Any) -> dict[str, Any]:
    """Validate caller-supplied constraints schema cleanly (raises ValueError on malformed inputs)."""
    if constraints is None:
        return {}
    if not isinstance(constraints, dict):
        raise ValueError("constraints must be a JSON object dictionary.")
    for k, v in constraints.items():
        if not isinstance(k, str) or k not in _SUPPORTED_CONSTRAINT_KEYS:
            raise ValueError(f"Unsupported constraint key '{k}'.")
        if k in ("min_words", "max_words", "exact_count"):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"Constraint '{k}' requires an integer, got {type(v).__name__}.")
            if (k == "min_words" and (v < 0 or v > 10_000)) or (
                k in ("max_words", "exact_count") and (v < 1 or v > 20_000)
            ):
                raise ValueError(f"Constraint '{k}' out of allowed range: {v}.")
        elif k in ("must_include", "must_exclude"):
            if not isinstance(v, list) or len(v) > 32 or not all(isinstance(x, str) and x for x in v):
                raise ValueError(f"Constraint '{k}' must be a list of <=32 non-empty strings.")
        elif k == "expected_values":
            if not isinstance(v, dict) or len(v) > 32:
                raise ValueError("Constraint 'expected_values' must be an object with <=32 keys.")
        elif k == "sort_order":
            if not isinstance(v, str) or v.lower() not in ("asc", "ascending", "desc", "descending"):
                raise ValueError("Constraint 'sort_order' must be ascending or descending.")
        elif k == "approximate_tolerance":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not (0.0 <= float(v) <= 0.5):
                raise ValueError("Constraint 'approximate_tolerance' must be a finite number in [0.0, 0.5].")
    if "min_words" in constraints and "max_words" in constraints:
        if int(constraints["min_words"]) > int(constraints["max_words"]):
            raise ValueError("Constraint 'min_words' cannot exceed 'max_words'.")
    return dict(constraints)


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
        raw_low = (ctx.response_text or "").lower()
        matched: list[str] = []
        negated_labels: list[str] = []
        for lbl in labels:
            pat = re.compile(rf"\b{re.escape(lbl)}\b")
            if pat.search(norm) or pat.search(raw_low):
                neg_pat = re.compile(
                    rf"\b(?:not|never|no|neither|nor|isn['’]t|wasn['’]t|aren['’]t)\s+(?:a\s+|an\s+|the\s+)?{re.escape(lbl)}\b"
                )
                if neg_pat.search(raw_low):
                    negated_labels.append(lbl)
                else:
                    matched.append(lbl)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        if negated_labels:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="classification_label_valid_only",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=f"Response explicitly negates allowed label(s) {negated_labels}.",
                failure_categories=["formatting_violation", "semantic_inconsistency"],
                verification_latency_ms=lat_ms,
                uncertainty=0.05,
                recovery_recommended=True,
                details={"negated_labels": negated_labels, "allowed_labels": labels},
            )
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
                "exactly ",
            )
        ) or bool(re.search(r"\b(?:give|list|return|output|provide)\s+\d+\s+(?:distinct\s+)?(?:numbers?|integers?)\b", q))

    def supports(self, ctx: VerificationContext) -> bool:
        return bool(ctx.constraints) or self._has_prompt_constraints(ctx.query)

    def _extract_sort_input_numbers(self, query: str) -> list[float]:
        # Capture input numbers associated with a sort instruction while skipping constraint numbers (none usually)
        m = re.search(r"\bsort\b(.*)", query, re.I | re.DOTALL)
        if not m:
            return []
        return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", m.group(1))]

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        failures: list[ResponseFailureCategory] = []
        notes: list[str] = []
        math_checks_run = 0
        format_checks_run = 0

        try:
            validate_constraints_dict(ctx.constraints)
        except ValueError as exc:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="constraint_check",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=f"Malformed constraint specification: {exc}",
                failure_categories=["constraint_violation"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.0,
                recovery_recommended=False,
            )

        text = ctx.response_text.strip()
        q_low = ctx.query.lower()

        if _NEGATION_IN_CONSTRAINT_RE.search(text):
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="constraint_check",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence="Response contains negation/refusal incompatible with direct constraint satisfaction.",
                failure_categories=["constraint_violation", "semantic_inconsistency"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.0,
                recovery_recommended=True,
            )

        nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", text)]

        if "ascending order" in q_low or str(ctx.constraints.get("sort_order", "")).lower() in ("asc", "ascending"):
            math_checks_run += 1
            src_nums = self._extract_sort_input_numbers(ctx.query)
            if len(nums) < 2 or nums != sorted(nums):
                failures.append("constraint_violation")
                notes.append(f"Expected numbers in ascending order, got {nums}.")
            elif src_nums and Counter(nums) != Counter(src_nums):
                failures.append("constraint_violation")
                notes.append(f"Sorted output numbers {nums} do not preserve input multiset {src_nums}.")
        if "descending order" in q_low or str(ctx.constraints.get("sort_order", "")).lower() in ("desc", "descending"):
            math_checks_run += 1
            src_nums = self._extract_sort_input_numbers(ctx.query)
            if len(nums) < 2 or nums != sorted(nums, reverse=True):
                failures.append("constraint_violation")
                notes.append(f"Expected numbers in descending order, got {nums}.")
            elif src_nums and Counter(nums) != Counter(src_nums):
                failures.append("constraint_violation")
                notes.append(f"Sorted output numbers {nums} do not preserve input multiset {src_nums}.")

        m_cnt = re.search(
            r"(?:exactly\s+|give\s+|list\s+|return\s+|output\s+|provide\s+)(\d+)\s+(?:distinct\s+)?(?:integers?|numbers?)\b",
            q_low,
        )
        req_count: Optional[int] = (
            int(ctx.constraints["exact_count"])
            if "exact_count" in ctx.constraints
            else (int(m_cnt.group(1)) if m_cnt else None)
        )
        if req_count is not None:
            math_checks_run += 1
            if len(nums) != req_count:
                failures.append("constraint_violation")
                notes.append(f"Expected {req_count} numbers, got {len(nums)} ({nums}).")

        if "integer" in q_low and any(k in q_low for k in ("distinct", "between", "sum ", "sort ", "give ", "list ")):
            math_checks_run += 1
            if not nums or not all(float(n).is_integer() for n in nums):
                failures.append("constraint_violation")
                notes.append(f"Expected integer values, got {nums}.")

        m_sum = re.search(r"sum\s+(?:to|equals?)\s+(-?\d+(?:\.\d+)?)", q_low)
        if m_sum:
            math_checks_run += 1
            target = float(m_sum.group(1))
            if not nums or abs(sum(nums) - target) > 1e-4:
                failures.append("constraint_violation")
                notes.append(f"Numbers {nums} sum to {sum(nums) if nums else 0}, expected {target}.")

        m_rng = re.search(r"between\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)", q_low)
        if m_rng and not ctx.expected_json_schema:
            lo, hi = float(m_rng.group(1)), float(m_rng.group(2))
            if lo <= hi:
                math_checks_run += 1
                if not nums or any(n < lo or n > hi for n in nums):
                    failures.append("constraint_violation")
                    notes.append(f"Values {nums} violate range [{lo}, {hi}].")

        if "distinct" in q_low and ("number" in q_low or "integer" in q_low):
            math_checks_run += 1
            if len(nums) < 2 or len(nums) != len(set(nums)):
                failures.append("constraint_violation")
                notes.append(f"Expected distinct numbers, got {nums}.")

        # Format / word-count / lexical constraints (never verify open-ended world truth!)
        if "min_words" in ctx.constraints:
            format_checks_run += 1
            if len(text.split()) < int(ctx.constraints["min_words"]):
                failures.append("constraint_violation")
                notes.append("Response below min_words constraint.")
        if "max_words" in ctx.constraints:
            format_checks_run += 1
            if len(text.split()) > int(ctx.constraints["max_words"]):
                failures.append("constraint_violation")
                notes.append("Response exceeded max_words constraint.")
        for req_tok in ctx.constraints.get("must_include", []):
            format_checks_run += 1
            if str(req_tok).lower() not in text.lower():
                failures.append("constraint_violation")
                notes.append(f"Missing required token '{req_tok}'.")
        for ban_tok in ctx.constraints.get("must_exclude", []):
            format_checks_run += 1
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

        # Length/inclusion checks or mixed factual prompts ONLY establish format compliance -> UNCERTAIN!
        has_open_factual = bool(_OPEN_FACTUAL_PROMPT_RE.search(q_low)) and math_checks_run == 0
        if format_checks_run > 0 and (math_checks_run == 0 or has_open_factual):
            return VerificationResult(
                status="UNCERTAIN",
                method=self.name,
                scope="constraints_only_not_factual",
                format_valid=True,
                semantic_verified=False,
                passed=None,
                evidence=(
                    f"Satisfied {format_checks_run} format/lexical constraint check(s); "
                    "factual correctness is not verified."
                ),
                failure_categories=["unverified_factual_statement"],
                verification_latency_ms=lat_ms,
                uncertainty=0.45,
                recovery_recommended=False,
            )

        if math_checks_run > 0:
            return VerificationResult(
                status="VERIFIED",
                method=self.name,
                scope="constraint_check",
                format_valid=True,
                semantic_verified=True,
                passed=True,
                evidence=f"Satisfied {math_checks_run + format_checks_run} deterministic constraint check(s).",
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
