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


def extract_verifiable_arithmetic(query: str) -> Optional[tuple[str, float]]:
    """Extract a single unambiguous arithmetic expression from query, returning (repr, value) or None."""
    # Ignore multi-entity / complex word problems (e.g., GSM8K multi-sentence stories) or JSON/code tasks
    q_low = query.lower()
    if any(tok in q_low for tok in ("def ", "json", "extract ", "invoice", "classify", "sort ", "passage:")):
        return None
    if len(re.findall(r"[.?!]", query)) >= 3:
        return None

    # 1. Explicit word-form binary arithmetic patterns
    for pat, fn, sym in _WORD_OP_PATTERNS:
        matches = pat.findall(query)
        if len(matches) == 1:
            a, b = float(matches[0][0]), float(matches[0][1])
            try:
                if sym == "/" and b == 0.0:
                    return None
                val = float(fn(a, b))
                if math.isfinite(val) and abs(val) <= _MAX_ABS_RESULT:
                    return f"{a:g} {sym} {b:g}", val
            except Exception:
                return None

    # 2. Direct symbolic expression (e.g., "What is (24 * 16) + 8?")
    # Extract longest candidate containing operators +, -, *, /
    cleaned_q = query.replace("×", "*").replace("÷", "/")
    # Avoid date strings like 2026-12-10
    if re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", cleaned_q):
        return None
    # Strip leading "what is / calculate / evaluate / compute" cleanly to inspect expression fragment
    expr_candidates = re.findall(r"[\d\.\s\(\)\+\-\*/]+", cleaned_q)
    op_candidates = [
        c.strip()
        for c in expr_candidates
        if re.search(r"\d\s*[\+\-\*/]\s*[\(\d\-]", c)
    ]
    if len(op_candidates) == 1:
        cand = op_candidates[0]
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
        pred_val = _extract_numeric_value(ctx.response_text)
        lat_ms = (time.perf_counter() - t0) * 1000.0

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
