"""Safe AST-only arithmetic parser and response verifier (never uses eval/exec)."""

from __future__ import annotations

import ast
import math
import operator
import re
import time
from typing import Any, Callable, Optional

from backend.evaluation.evaluator import _extract_numeric_value
from backend.verification.base import BaseVerifier, VerificationContext, VerificationResult

_MAX_AST_NODES = 64
_MAX_EXPRESSION_CHARS = 180
_MAX_ABS_EXPONENT = 16
_MAX_ABS_RESULT = 1e15

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Explicit arithmetic expressions (must contain at least one arithmetic operator!)
_INLINE_EXPR_RE = re.compile(
    r"([-+]?\d+(?:\.\d+)?(?:\s*[\+\-\*/%]\s*[-+]?\d+(?:\.\d+)?)+|"
    r"\([-+]?\d+(?:\.\d+)?\s*[\+\-\*/%]\s*[-+]?\d+(?:\.\d+)?\)(?:\s*[\+\-\*/%]\s*\(?\s*[-+]?\d+(?:\.\d+)?\s*\)?)*)"
)
_WORD_OP_PATTERNS: list[tuple[re.Pattern[str], Callable[[float, float], float], str]] = [
    (
        re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:multiplied by|times)\s+(-?\d+(?:\.\d+)?)", re.I),
        operator.mul,
        "*",
    ),
    (
        re.compile(r"product\s+of\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)", re.I),
        operator.mul,
        "*",
    ),
    (
        re.compile(r"(-?\d+(?:\.\d+)?)\s+(?:divided by|over)\s+(-?\d+(?:\.\d+)?)", re.I),
        operator.truediv,
        "/",
    ),
    (
        re.compile(r"sum\s+of\s+(-?\d+(?:\.\d+)?)\s+and\s+(-?\d+(?:\.\d+)?)", re.I),
        operator.add,
        "+",
    ),
    (
        re.compile(r"(-?\d+(?:\.\d+)?)\s+plus\s+(-?\d+(?:\.\d+)?)", re.I),
        operator.add,
        "+",
    ),
    (
        re.compile(r"(-?\d+(?:\.\d+)?)\s+minus\s+(-?\d+(?:\.\d+)?)", re.I),
        operator.sub,
        "-",
    ),
    (
        re.compile(r"(-?\d+(?:\.\d+)?)\s*%\s*of\s+(-?\d+(?:\.\d+)?)", re.I),
        lambda pct, base: (pct / 100.0) * base,
        "% of",
    ),
]


def safe_eval_arithmetic_expr(expr: str) -> float:
    """Safely evaluate bounded numerical arithmetic expressions using Python AST whitelist only."""
    cleaned = expr.strip()
    if not cleaned or len(cleaned) > _MAX_EXPRESSION_CHARS:
        raise ValueError("Arithmetic expression is empty or exceeds size limit.")
    tree = ast.parse(cleaned, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_AST_NODES:
        raise ValueError(f"Expression AST exceeds node limit ({len(nodes)} > {_MAX_AST_NODES}).")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite constant.")
            return val
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                left = _eval(node.left)
                right = _eval(node.right)
                if abs(right) > _MAX_ABS_EXPONENT:
                    raise ValueError(f"Exponent {right} exceeds safe bound {_MAX_ABS_EXPONENT}.")
                res = math.pow(left, right)
                if not math.isfinite(res) or abs(res) > _MAX_ABS_RESULT:
                    raise ValueError("Result exceeds safe numerical bounds.")
                return float(res)
            if type(node.op) in _BIN_OPS:
                left = _eval(node.left)
                right = _eval(node.right)
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
                    raise ZeroDivisionError("Division by zero.")
                res = float(_BIN_OPS[type(node.op)](left, right))
                if not math.isfinite(res) or abs(res) > _MAX_ABS_RESULT:
                    raise ValueError("Result exceeds safe numerical bounds.")
                return res
        raise ValueError(f"Disallowed AST node in arithmetic expression: {type(node).__name__}")

    return _eval(tree)


_ARITH_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|neither|nor|isn['’]t|aren['’]t|wasn['’]t|cannot|can['’]t|won['’]t|incorrect|wrong|false)\b|!=",
    re.I,
)
_DISJUNCTION_RE = re.compile(
    r"\b(?:or|either|versus|vs\.?|maybe|perhaps|approx(?:imately)?|around|roughly)\b",
    re.I,
)
_UNIT_FOLLOW_RE = re.compile(
    r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s+(kilograms?|grams?|kg|g|mg|pounds?|lbs?|ounces?|oz|meters?|metres?|km|cm|mm|miles?|feet|foot|ft|inches?|liters?|litres?|gallons?|hours?|hrs?|minutes?|mins?|seconds?|secs?|dollars?|euros?|percent|celsius|fahrenheit)\b",
    re.I,
)


def _normalize_word_math_clause(query: str) -> Optional[str]:
    """Normalize bounded arithmetic word operators across the entire core clause."""
    cleaned = query.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
    # Strip single leading question verb and trailing answer-only / punctuation suffixes
    cleaned = re.sub(
        r"^(?:what\s+is|what['’]s|calculate|compute|evaluate|find|solve|what\s+does)\s+",
        "",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(
        r"(?:\.\s*(?:return|output|answer|give|respond|provide)\b[^.?!]*)$",
        "",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\s*(?:equal\s+to|equals?|is\s+equal\s+to)?\s*[?.!]*$", "", cleaned, flags=re.I).strip()

    replacements = [
        (r"\bto\s+the\s+power\s+of\b", "**"),
        (r"\bdivided\s+by\b", "/"),
        (r"\bmultiplied\s+by\b", "*"),
        (r"\btimes\b", "*"),
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\bover\b", "/"),
        (r"\bmodulo\b|\bmod\b", "%"),
    ]
    norm = cleaned
    for pat, sym in replacements:
        norm = re.sub(pat, f" {sym} ", norm, flags=re.I)
    norm = re.sub(r"\s+", " ", norm).strip()
    if (
        norm
        and re.match(r"^[\d\.\s\(\)\+\-\*/%]+$", norm)
        and re.search(r"[\+\-\*/%]", norm)
        and re.search(r"\d", norm)
    ):
        return norm
    return None


def extract_verifiable_arithmetic(query: str) -> Optional[tuple[str, float]]:
    """Extract a single unambiguous arithmetic expression from query, returning (repr, value) or None."""
    # Ignore multi-entity / complex word problems (e.g., GSM8K multi-sentence stories) or JSON/code tasks
    q_low = query.lower()
    if any(tok in q_low for tok in ("def ", "json", "extract ", "invoice", "classify", "sort ", "passage:")):
        return None
    if len(re.findall(r"[.?!]", query)) >= 3:
        return None
    # Avoid date strings like 2026-12-10
    if re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", query):
        return None

    # 1. Full-clause normalized word/symbolic expression (prevents partial parses like "2 plus 3 times 4" -> 5)
    full_norm = _normalize_word_math_clause(query)
    if full_norm is not None:
        try:
            val = safe_eval_arithmetic_expr(full_norm)
            return full_norm, val
        except Exception:
            return None

    # 2. Explicit two-operand natural phrasing (only valid when ALL numbers and ops in query are consumed)
    query_nums = re.findall(r"[-+]?\d+(?:\.\d+)?", query)
    for pat, fn, sym in _WORD_OP_PATTERNS:
        matches = pat.findall(query)
        if len(matches) == 1:
            a, b = float(matches[0][0]), float(matches[0][1])
            leftover = pat.sub(" ", query)
            if len(query_nums) != 2 or re.search(
                r"\b(?:plus|minus|times|multiplied|divided|over|mod|modulo)\b|[\+\*/]", leftover, re.I
            ):
                return None
            try:
                if sym == "/" and b == 0.0:
                    return None
                val = float(fn(a, b))
                if math.isfinite(val) and abs(val) <= _MAX_ABS_RESULT:
                    return f"{a:g} {sym} {b:g}", val
            except Exception:
                return None

    # 3. Single unambiguous inline symbolic expression only when no unconsumed numeric/operator tokens remain
    cleaned_q = query.replace("×", "*").replace("÷", "/")
    if re.search(r"\b(?:plus|minus|times|multiplied|divided|modulo|mod)\b", cleaned_q, re.I):
        return None
    expr_candidates = re.findall(r"[\d\.\s\(\)\+\-\*/]+", cleaned_q)
    op_candidates = [
        c.strip()
        for c in expr_candidates
        if re.search(r"\d\s*[\+\-\*/]\s*[\(\d\-]", c)
    ]
    if len(op_candidates) == 1:
        cand = op_candidates[0]
        cand_nums = re.findall(r"[-+]?\d+(?:\.\d+)?", cand)
        if len(cand_nums) != len(query_nums):
            return None
        try:
            val = safe_eval_arithmetic_expr(cand)
            return cand, val
        except Exception:
            return None
    return None


class ArithmeticVerifier(BaseVerifier):
    """Independently evaluates bounded symbolic/simple word arithmetic using AST whitelist."""

    name = "arithmetic_ast_verifier"

    def __init__(self, tolerance: float = 1e-4) -> None:
        self.tolerance = float(tolerance)

    def supports(self, ctx: VerificationContext) -> bool:
        return extract_verifiable_arithmetic(ctx.query) is not None

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        parsed = extract_verifiable_arithmetic(ctx.query)
        if parsed is None:
            return VerificationResult(
                status="UNSUPPORTED",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=None,
                semantic_verified=False,
                passed=None,
                evidence="Query does not contain an unambiguously parseable arithmetic expression.",
                failure_categories=["unsupported_verification"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=1.0,
            )

        expr_str, expected_val = parsed
        # Format clean int if exact integer value
        clean_expected: Any = int(expected_val) if float(expected_val).is_integer() else round(expected_val, 6)
        raw_resp = (ctx.response_text or "").strip()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        # Reject negated / contradictory arithmetic statements ("The answer is not 5.")
        if _ARITH_NEGATION_RE.search(raw_resp):
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence="Response contains negation contradicting a direct arithmetic result.",
                failure_categories=["invalid_numerical_answer", "semantic_inconsistency"],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "negated": True},
            )

        # Reject ambiguous/conflicting candidate answers ("6 or 5", multiple trailing conclusion numbers)
        last_line = [ln.strip() for ln in raw_resp.splitlines() if ln.strip()][-1] if raw_resp else ""
        # Inspect final clause after optional '=' sign when equation is shown (e.g., "2 + 3 = 5" vs "2+3 = 6 or 5")
        conclusion = last_line.split("=")[-1] if "=" in last_line else last_line
        concl_nums = [float(x.replace(",", "")) for x in re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", conclusion)]
        distinct_concl = []
        for n in concl_nums:
            if not any(abs(n - prev) <= self.tolerance for prev in distinct_concl):
                distinct_concl.append(n)
        if len(distinct_concl) > 1 or (_DISJUNCTION_RE.search(raw_resp) and len(distinct_concl) >= 1):
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=f"Response contains conflicting or ambiguous numerical answers ({distinct_concl}).",
                failure_categories=["invalid_numerical_answer", "constraint_violation"],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "conflicting_values": distinct_concl},
            )

        # Reject unsolicited measurement units ("5 kilograms" for dimensionless query "What is 2+3?")
        query_has_unit = bool(_UNIT_FOLLOW_RE.search(ctx.query) or re.search(r"\b(in\s+(?:kg|meters?|dollars?|hours?|percent)|%)\b", ctx.query, re.I))
        unit_match = _UNIT_FOLLOW_RE.search(raw_resp)
        if unit_match and not query_has_unit:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=f"Response attaches unsolicited measurement unit ('{unit_match.group(1)}') to dimensionless arithmetic query.",
                failure_categories=["invalid_numerical_answer", "formatting_violation"],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "unsolicited_unit": unit_match.group(1)},
            )

        pred_val = _extract_numeric_value(raw_resp)
        if pred_val is None:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=f"Parsed arithmetic expression '{expr_str}' (= {clean_expected}), but no numeric answer was extracted from response.",
                failure_categories=["invalid_numerical_answer"],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "extracted": None},
            )

        ok = abs(pred_val - expected_val) <= self.tolerance
        if ok:
            return VerificationResult(
                status="VERIFIED",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=True,
                semantic_verified=True,
                passed=True,
                evidence=f"Parsed expression '{expr_str}' = {clean_expected}; extracted answer {pred_val:g} matches within tolerance.",
                failure_categories=[],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=False,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "extracted": pred_val},
            )

        return VerificationResult(
            status="INVALID",
            method=self.name,
            scope="arithmetic_exact",
            format_valid=True,
            semantic_verified=False,
            passed=False,
            evidence=f"Parsed expression '{expr_str}' = {clean_expected}, but model answered {pred_val:g}.",
            failure_categories=["invalid_numerical_answer"],
            verification_latency_ms=lat_ms,
            uncertainty=0.0,
            recovery_recommended=True,
            deterministic_answer=clean_expected,
            details={"expression": expr_str, "expected": clean_expected, "extracted": pred_val},
        )
