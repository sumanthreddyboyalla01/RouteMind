"""Safe AST-only arithmetic parser and response verifier (never uses eval/exec)."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import ast
import json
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
    r"\b(?:or|either|versus|vs\.?|maybe|perhaps|possibly|probably|likely|unsure|uncertain|approx(?:imately)?|around|roughly|guess)\b|\bmight\s+be\b|\bcould\s+be\b",
    re.I,
)
_UNIT_FOLLOW_RE = re.compile(
    r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|\b[a-zA-Z]{1,24}\b)",
    re.I,
)
_COMPOUND_QUESTION_RE = re.compile(
    r"\?\s*\S|[;]|"
    r"\b(?:and|then|also|plus)\s+(?:what|who|when|where|why|how|which|explain|extract|classify|list|name|write|describe|calculate|compute|return|give|find|define)\b",
    re.I,
)


_OUTPUT_DIRECTIVE_SUFFIX_RE = re.compile(
    r"(?:[.?!]\s*(?:please\s+)?(?:return|output|answer|give|respond|provide)\s+(?:with\s+)?(?:only|just|strictly)\s+(?:the\s+)?(?:final\s+)?(?:number|integer|numeric(?:\s+answer)?|result|answer)\s*[.!]?\s*)$",
    re.I,
)


def _normalize_word_math_clause(query: str) -> Optional[str]:
    """Normalize bounded arithmetic word operators across the entire core clause."""
    cleaned = query.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
    cleaned = _OUTPUT_DIRECTIVE_SUFFIX_RE.sub("", cleaned).strip()
    # Strip single leading question verb and trailing equal/punctuation ONLY cleanly
    cleaned = re.sub(
        r"^(?:what\s+is|what['’]s|calculate|compute|evaluate|find|solve|what\s+does)\s+",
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
    core_q = _OUTPUT_DIRECTIVE_SUFFIX_RE.sub("", (query or "").strip()).strip()
    # Reject compound multi-part questions or non-pure arithmetic tasks
    q_low = core_q.lower()
    if any(tok in q_low for tok in ("def ", "json", "extract ", "invoice", "classify", "sort ", "passage:")):
        return None
    if _COMPOUND_QUESTION_RE.search(core_q):
        return None
    if len(re.findall(r"[.?!]", core_q)) >= 3:
        return None
    # Avoid date strings like 2026-12-10
    if re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", core_q):
        return None

    # 1. Full-clause normalized word/symbolic expression (prevents partial parses like "2 plus 3 times 4" -> 5)
    full_norm = _normalize_word_math_clause(core_q)
    if full_norm is not None:
        try:
            val = safe_eval_arithmetic_expr(full_norm)
            return full_norm, val
        except Exception:
            return None

    # 2. Explicit two-operand natural phrasing (only valid when ALL numbers and ops in query are consumed)
    query_nums = re.findall(r"[-+]?\d+(?:\.\d+)?", core_q)
    for pat, fn, sym in _WORD_OP_PATTERNS:
        matches = pat.findall(core_q)
        if len(matches) == 1:
            a, b = float(matches[0][0]), float(matches[0][1])
            leftover = pat.sub(" ", core_q)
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
    cleaned_q = core_q.replace("×", "*").replace("÷", "/")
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


def _parse_arith_segment(seg: str) -> Optional[float]:
    """Parse a single side of an equation segment as finite number or safe arithmetic expression."""
    cleaned = seg.strip().rstrip(".")
    if not cleaned:
        return None
    if re.fullmatch(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", cleaned):
        try:
            val = float(cleaned.replace(",", ""))
            return val if math.isfinite(val) else None
        except ValueError:
            return None
    norm = _normalize_word_math_clause(cleaned) or cleaned.replace("×", "*").replace("÷", "/").replace("−", "-")
    try:
        return safe_eval_arithmetic_expr(norm)
    except Exception:
        return None


def _strict_no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key '{k}' is invalid.")
        out[k] = v
    return out


def _reject_non_finite_json(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{val}'.")


def _extract_unit_tokens_from_query(query: str) -> set[str]:
    """Extract only explicit physical/currency units explicitly requested in query (never '%' alone)."""
    units: set[str] = set()
    q_low = (query or "").lower()
    if "%" in q_low or re.search(r"\bpercent(?:age)?\b", q_low):
        # '%' in `10% of 50` does NOT authorize kilograms; only '%' when phrasing asks 'as a percentage' / 'in percent'
        if re.search(r"\b(?:as\s+a\s+percent(?:age)?|in\s+percent(?:age)?|in\s+%)\b", q_low):
            units.add("%")
            units.add("percent")
    for m in re.finditer(
        r"\b(?:in|as)\s+(kilograms?|grams?|kg|g|mg|pounds?|lbs?|ounces?|oz|meters?|metres?|km|cm|mm|miles?|feet|foot|ft|inches?|liters?|litres?|gallons?|hours?|hrs?|minutes?|mins?|seconds?|secs?|dollars?|euros?|celsius|fahrenheit)\b",
        q_low,
    ):
        units.add(m.group(1).lower())
    return units


def _extract_canonical_arithmetic_answer(
    raw_resp: str, expected_val: float, tol: float, query: str
) -> tuple[Optional[float], Optional[str], list[str]]:
    """Strict complete-response canonical contract for arithmetic verification (RM-50).

    Accepts ONLY:
      - Bare finite scalar number (or \\boxed{number})
      - Single valid balanced arithmetic equation (e.g. `2+3=5`, all '=' sides equal expected_val)
      - Single explicit canonical answer sentence (`Answer: 5`, `The answer is 5.`)
      - Strict single-key duplicate-free JSON scalar (`{"answer": 5}`)
    Rejects multi-line contradictions/distractors, false intermediate steps, arbitrary unrelated prose,
    counterfactual modals, hedging, and unsolicited units.
    """
    text = (raw_resp or "").strip()
    if not text:
        return None, "Empty response.", ["invalid_numerical_answer"]

    # Strip single surrounding code fence cleanly if exact block
    if text.startswith("```"):
        lines_f = text.splitlines()
        if len(lines_f) >= 2 and lines_f[-1].strip() == "```":
            text = "\n".join(lines_f[1:-1]).strip()

    # Strict duplicate-free JSON scalar support {"answer": N} / {"result": N} / {"value": N}
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(
                text,
                object_pairs_hook=_strict_no_dup_pairs,
                parse_constant=_reject_non_finite_json,
            )
            if isinstance(obj, dict) and len(obj) == 1:
                for k in ("answer", "result", "value"):
                    if k in obj:
                        v = obj[k]
                        if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                            return float(v), None, []
            return None, "JSON response did not contain a valid single scalar answer key.", ["invalid_numerical_answer", "formatting_violation"]
        except ValueError as exc:
            return None, f"Response JSON is malformed or has duplicate/non-finite keys: {exc}", ["invalid_json", "invalid_numerical_answer"]

    if _DISJUNCTION_RE.search(text):
        return None, "Response contains hedging, uncertainty, or conflicting disjunctions.", ["invalid_numerical_answer", "constraint_violation"]

    if re.search(r"\b(?:should|would|could|might|may)\s+(?:have\s+been|be)\b|\bused\s+to\s+be\b", text, re.I):
        return None, "Response uses counterfactual or uncertain modal phrasing instead of asserting the answer.", ["invalid_numerical_answer", "constraint_violation"]

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Reject arbitrary multi-line prose, distractors, or false intermediate lines ("6\n2+3=5", "Step 1: ...\n5", "The capital...\n5")
    if len(lines) != 1:
        return (
            None,
            "Arithmetic verifier strict contract requires a single unambiguous answer/equation line without extraneous lines or unverified prose.",
            ["invalid_numerical_answer", "formatting_violation"],
        )

    line = lines[0]
    allowed_units = _extract_unit_tokens_from_query(query)

    # Validate single equation line (`lhs = rhs`, all segments must evaluate equal within tol AND match expected)
    if "=" in line:
        if ":" in line:
            return None, "Equation lines with prefixes/annotations are outside strict canonical grammar.", ["invalid_numerical_answer", "formatting_violation"]
        segs = [s.strip() for s in line.split("=")]
        if len(segs) < 2 or any(not s for s in segs):
            return None, f"Malformed equation '{line}'.", ["invalid_numerical_answer", "semantic_inconsistency"]
        vals = [_parse_arith_segment(s) for s in segs]
        if any(v is None for v in vals):
            return None, f"Equation '{line}' contains non-arithmetic or unparseable segments.", ["invalid_numerical_answer", "semantic_inconsistency"]
        base_v = vals[0]
        assert base_v is not None
        if any(abs(v - base_v) > tol for v in vals[1:] if v is not None):
            return None, f"Equation '{line}' is mathematically false ({vals}).", ["invalid_numerical_answer", "semantic_inconsistency"]
        return float(vals[-1]), None, []  # type: ignore[arg-type]

    # Check unsolicited '%' or word unit on numeric answer (catching both "5kg" and "5 kilograms")
    if re.search(r"\d\s*%", line) and "%" not in allowed_units:
        return None, "Response attaches unsolicited '%' percentage unit to arithmetic query.", ["invalid_numerical_answer", "formatting_violation"]
    um = re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*([a-zA-Z]{1,24})\b", line)
    if um:
        unit_tok = um.group(1).lower()
        if unit_tok not in allowed_units:
            return None, f"Response attaches unsolicited unit ('{um.group(1)}') not requested by query.", ["invalid_numerical_answer", "formatting_violation"]

    m_bare = re.fullmatch(r"([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\.?", line)
    if m_bare:
        val = float(m_bare.group(1).replace(",", ""))
        return (val, None, []) if math.isfinite(val) else (None, "Non-finite value.", ["invalid_numerical_answer"])

    m_box = re.fullmatch(r"\\boxed\{\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*\}\.?", line)
    if m_box:
        val = float(m_box.group(1).replace(",", ""))
        return (val, None, []) if math.isfinite(val) else (None, "Non-finite value.", ["invalid_numerical_answer"])

    m_prose = re.fullmatch(
        r"(?:(?:the\s+)?(?:final\s+)?answer\s+is|(?:the\s+)?result\s+is|(?:final\s+)?answer|result)\s*[:\s]\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\.?",
        line,
        flags=re.I,
    )
    if m_prose:
        val = float(m_prose.group(1).replace(",", ""))
        return (val, None, []) if math.isfinite(val) else (None, "Non-finite value.", ["invalid_numerical_answer"])

    if allowed_units:
        m_u = re.fullmatch(r"(?:answer\s*[:\s]\s*)?([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent|[a-zA-Z]{1,24})\.?", line, flags=re.I)
        if m_u and m_u.group(2).lower() in allowed_units:
            val = float(m_u.group(1).replace(",", ""))
            return (val, None, []) if math.isfinite(val) else (None, "Non-finite value.", ["invalid_numerical_answer"])

    return None, "Response does not match strict single-line canonical arithmetic contract.", ["invalid_numerical_answer", "formatting_violation"]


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

        eff_tol = min(self.tolerance, max(1e-9, abs(expected_val) * 1e-4))
        pred_val, err_msg, err_cats = _extract_canonical_arithmetic_answer(
            raw_resp, expected_val, eff_tol, ctx.query
        )
        if pred_val is None:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=err_msg
                or f"Parsed arithmetic expression '{expr_str}' (= {clean_expected}), but response did not match canonical answer grammar.",
                failure_categories=err_cats or ["invalid_numerical_answer"],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "extracted": None},
            )

        ok = abs(pred_val - expected_val) <= eff_tol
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
