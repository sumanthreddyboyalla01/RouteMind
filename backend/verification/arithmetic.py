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
_MAX_ABS_RESULT = 10**18
_MAX_FRAC_BITS = 192

_BIN_OPS_EXACT: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: lambda a, b: Fraction(int(a // b), 1),
    ast.Mod: operator.mod,
}
_UNARY_OPS_EXACT: dict[type[ast.unaryop], Callable[[Fraction], Fraction]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Explicit arithmetic expressions (must contain at least one arithmetic operator!)
_INLINE_EXPR_RE = re.compile(
    r"([-+]?\d+(?:\.\d+)?(?:\s*[\+\-\*/%]\s*[-+]?\d+(?:\.\d+)?)+|"
    r"\([-+]?\d+(?:\.\d+)?\s*[\+\-\*/%]\s*[-+]?\d+(?:\.\d+)?\)(?:\s*[\+\-\*/%]\s*\(?\s*[-+]?\d+(?:\.\d+)?\s*\)?)*)"
)
_WORD_OP_PATTERNS: list[tuple[re.Pattern[str], Callable[[Fraction, Fraction], Fraction], str]] = [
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
        lambda pct, base: (pct / Fraction(100)) * base,
        "% of",
    ),
]


def _check_fraction_bounds(val: Fraction) -> Fraction:
    if val.numerator.bit_length() > _MAX_FRAC_BITS or val.denominator.bit_length() > _MAX_FRAC_BITS:
        raise ValueError("Rational fraction bit-length exceeds safe bounds.")
    if abs(val) > _MAX_ABS_RESULT:
        raise ValueError("Result exceeds safe numerical bounds.")
    return val


def safe_eval_arithmetic_expr_exact(expr: str) -> Fraction:
    """Safely evaluate bounded arithmetic expressions into exact Fraction using AST whitelist only."""
    cleaned = expr.strip()
    if not cleaned or len(cleaned) > _MAX_EXPRESSION_CHARS:
        raise ValueError("Arithmetic expression is empty or exceeds size limit.")
    tree = ast.parse(cleaned, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_AST_NODES:
        raise ValueError(f"Expression AST exceeds node limit ({len(nodes)} > {_MAX_AST_NODES}).")

    def _eval(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            seg = ast.get_source_segment(cleaned, node)
            raw_tok = seg.strip() if seg else str(node.value)
            try:
                dec = Decimal(raw_tok)
            except InvalidOperation:
                dec = Decimal(str(node.value))
            if not dec.is_finite():
                raise ValueError("Non-finite constant.")
            return _check_fraction_bounds(Fraction(dec))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS_EXACT:
            return _check_fraction_bounds(_UNARY_OPS_EXACT[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                left = _eval(node.left)
                right = _eval(node.right)
                if right.denominator != 1 or abs(right.numerator) > _MAX_ABS_EXPONENT:
                    raise ValueError(f"Exponent {right} exceeds integer safe bound {_MAX_ABS_EXPONENT}.")
                exp_int = int(right.numerator)
                if left == 0 and exp_int < 0:
                    raise ZeroDivisionError("Zero raised to negative power.")
                return _check_fraction_bounds(left**exp_int)
            if type(node.op) in _BIN_OPS_EXACT:
                left = _eval(node.left)
                right = _eval(node.right)
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                    raise ZeroDivisionError("Division by zero.")
                return _check_fraction_bounds(_BIN_OPS_EXACT[type(node.op)](left, right))
        raise ValueError(f"Disallowed AST node in arithmetic expression: {type(node).__name__}")

    return _eval(tree)


def safe_eval_arithmetic_expr(expr: str) -> float:
    """Compatibility wrapper returning float from exact rational AST evaluator."""
    res = float(safe_eval_arithmetic_expr_exact(expr))
    if not math.isfinite(res):
        raise ValueError("Result overflows IEEE-754 float.")
    return res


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


def _is_terminating_decimal(frac: Fraction) -> bool:
    """Return True iff reduced Fraction has only prime factors 2 and 5 in denominator."""
    d = abs(frac.denominator)
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    return d == 1


def _format_exact_fraction(frac: Fraction) -> int | str:
    """Render exact Fraction without precision loss (never rounds nonzero to 0.0)."""
    if frac.denominator == 1:
        return int(frac.numerator)
    if _is_terminating_decimal(frac):
        sign = "-" if frac.numerator < 0 else ""
        num = abs(frac.numerator)
        den = frac.denominator
        c2 = 0
        t = den
        while t % 2 == 0:
            t //= 2
            c2 += 1
        c5 = 0
        while t % 5 == 0:
            t //= 5
            c5 += 1
        exp10 = max(c2, c5)
        scaled = num * (2 ** (exp10 - c2)) * (5 ** (exp10 - c5))
        digits = str(scaled).rjust(exp10 + 1, "0")
        int_part = digits[:-exp10] or "0"
        frac_part = digits[-exp10:].rstrip("0")
        return f"{sign}{int_part}.{frac_part}" if frac_part else f"{sign}{int_part}"
    return f"{frac.numerator}/{frac.denominator}"


def extract_verifiable_arithmetic_exact(query: str) -> Optional[tuple[str, Fraction]]:
    """Extract a single unambiguous arithmetic expression into exact Fraction, or None."""
    core_q = _OUTPUT_DIRECTIVE_SUFFIX_RE.sub("", (query or "").strip()).strip()
    q_low = core_q.lower()
    if any(tok in q_low for tok in ("def ", "json", "extract ", "invoice", "classify", "sort ", "passage:")):
        return None
    if _COMPOUND_QUESTION_RE.search(core_q):
        return None
    if len(re.findall(r"[?!]|(?<!\d)\.(?!\d)", core_q)) >= 3:
        return None
    if re.search(r"\b\d{4}-\d{1,2}-\d{1,2}\b", core_q):
        return None

    # 1. Full-clause normalized word/symbolic expression
    full_norm = _normalize_word_math_clause(core_q)
    if full_norm is not None:
        try:
            val = safe_eval_arithmetic_expr_exact(full_norm)
            return full_norm, val
        except Exception:
            return None

    # 2. Explicit two-operand natural phrasing (exact Fraction operands)
    query_nums = re.findall(r"[-+]?\d+(?:\.\d+)?", core_q)
    for pat, fn, sym in _WORD_OP_PATTERNS:
        matches = pat.findall(core_q)
        if len(matches) == 1:
            a = Fraction(Decimal(matches[0][0]))
            b = Fraction(Decimal(matches[0][1]))
            leftover = pat.sub(" ", core_q)
            if len(query_nums) != 2 or re.search(
                r"\b(?:plus|minus|times|multiplied|divided|over|mod|modulo)\b|[\+\*/]", leftover, re.I
            ):
                return None
            try:
                if sym == "/" and b == 0:
                    return None
                val = _check_fraction_bounds(fn(a, b))
                return f"{matches[0][0]} {sym} {matches[0][1]}", val
            except Exception:
                return None

    # 3. Single unambiguous inline symbolic expression only when no unconsumed tokens remain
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
            val = safe_eval_arithmetic_expr_exact(cand)
            return cand, val
        except Exception:
            return None
    return None


def extract_verifiable_arithmetic(query: str) -> Optional[tuple[str, float]]:
    """Compatibility wrapper returning (expr, float_value) or None."""
    exact = extract_verifiable_arithmetic_exact(query)
    if exact is None:
        return None
    return exact[0], float(exact[1])


def _parse_exact_number_token(tok: str) -> Optional[Fraction]:
    s = tok.strip().rstrip(".").replace(",", "")
    if not s:
        return None
    m_frac = re.fullmatch(r"([-+]?\d+)\s*/\s*([-+]?\d+)", s)
    if m_frac:
        try:
            num, den = int(m_frac.group(1)), int(m_frac.group(2))
            if den == 0:
                return None
            return _check_fraction_bounds(Fraction(num, den))
        except Exception:
            return None
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", s):
        return None
    try:
        dec = Decimal(s)
        if not dec.is_finite():
            return None
        exp = dec.as_tuple().exponent
        if isinstance(exp, int) and (exp < -30 or exp > 30):
            return None
        return _check_fraction_bounds(Fraction(dec))
    except Exception:
        return None


def _parse_arith_segment_exact(seg: str) -> Optional[Fraction]:
    """Parse a single side of an equation segment as exact rational Fraction or arithmetic AST."""
    direct = _parse_exact_number_token(seg)
    if direct is not None:
        return direct
    cleaned = seg.strip().rstrip(".")
    norm = _normalize_word_math_clause(cleaned) or cleaned.replace("×", "*").replace("÷", "/").replace("−", "-")
    try:
        return safe_eval_arithmetic_expr_exact(norm)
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


_NUM_RE_STR = r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?|[-+]?\d+\s*/\s*[-+]?\d+)"


def _extract_canonical_arithmetic_answer(
    raw_resp: str, query: str
) -> tuple[Optional[Fraction], bool, Optional[str], list[str]]:
    """Strict complete-response canonical contract returning (exact Fraction, is_approx_decimal, err, cats)."""
    text = (raw_resp or "").strip()
    if not text:
        return None, False, "Empty response.", ["invalid_numerical_answer"]

    if text.startswith("```"):
        lines_f = text.splitlines()
        if len(lines_f) >= 2 and lines_f[-1].strip() == "```":
            text = "\n".join(lines_f[1:-1]).strip()

    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(
                text,
                object_pairs_hook=_strict_no_dup_pairs,
                parse_constant=_reject_non_finite_json,
                parse_float=Decimal,
            )
            if isinstance(obj, dict) and len(obj) == 1:
                for k in ("answer", "result", "value"):
                    if k in obj:
                        v = obj[k]
                        if not isinstance(v, bool) and isinstance(v, (int, Decimal)):
                            frac = _parse_exact_number_token(str(v))
                            if frac is not None:
                                return frac, isinstance(v, Decimal), None, []
            return None, False, "JSON response did not contain a valid single scalar answer key.", ["invalid_numerical_answer", "formatting_violation"]
        except ValueError as exc:
            return None, False, f"Response JSON is malformed or has duplicate/non-finite keys: {exc}", ["invalid_json", "invalid_numerical_answer"]

    if _DISJUNCTION_RE.search(text):
        return None, False, "Response contains hedging, uncertainty, or conflicting disjunctions.", ["invalid_numerical_answer", "constraint_violation"]

    if re.search(r"\b(?:should|would|could|might|may)\s+(?:have\s+been|be)\b|\bused\s+to\s+be\b", text, re.I):
        return None, False, "Response uses counterfactual or uncertain modal phrasing instead of asserting the answer.", ["invalid_numerical_answer", "constraint_violation"]

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) != 1:
        return (
            None,
            False,
            "Arithmetic verifier strict contract requires a single unambiguous answer/equation line without extraneous lines or unverified prose.",
            ["invalid_numerical_answer", "formatting_violation"],
        )

    line = lines[0]
    allowed_units = _extract_unit_tokens_from_query(query)

    # Check exact equation FIRST if '=' is present, OR single exact fraction if line has '/' and '='
    if "=" in line:
        if ":" in line:
            return None, False, "Equation lines with prefixes/annotations are outside strict canonical grammar.", ["invalid_numerical_answer", "formatting_violation"]
        segs = [s.strip() for s in line.split("=")]
        if len(segs) < 2 or any(not s for s in segs):
            return None, False, f"Malformed equation '{line}'.", ["invalid_numerical_answer", "semantic_inconsistency"]
        vals = [_parse_arith_segment_exact(s) for s in segs]
        if any(v is None for v in vals):
            return None, False, f"Equation '{line}' contains non-arithmetic or unparseable segments.", ["invalid_numerical_answer", "semantic_inconsistency"]
        base_f = vals[0]
        assert base_f is not None
        if any(v != base_f for v in vals[1:] if v is not None):
            return None, False, f"Equation '{line}' is mathematically false ({[str(v) for v in vals]}).", ["invalid_numerical_answer", "semantic_inconsistency"]
        last_seg = segs[-1]
        is_dec = "." in last_seg and "/" not in last_seg
        return vals[-1], is_dec, None, []  # type: ignore[arg-type]

    # Check unsolicited '%' or word units (strip valid scientific exponent before letter scan)
    line_unit_scan = re.sub(r"([-+]?\d+(?:,\d{3})*(?:\.\d+)?)[eE][+-]?\d+", r"\1", line)
    if re.search(r"\d\s*%", line_unit_scan) and "%" not in allowed_units:
        return None, False, "Response attaches unsolicited '%' percentage unit to arithmetic query.", ["invalid_numerical_answer", "formatting_violation"]
    um = re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*([a-zA-Z]{1,24})\b", line_unit_scan)
    if um:
        unit_tok = um.group(1).lower()
        if unit_tok not in allowed_units:
            return None, False, f"Response attaches unsolicited unit ('{um.group(1)}') not requested by query.", ["invalid_numerical_answer", "formatting_violation"]

    m_bare = re.fullmatch(rf"{_NUM_RE_STR}\.?", line)
    if m_bare:
        tok = m_bare.group(1)
        fval = _parse_exact_number_token(tok)
        if fval is not None:
            return fval, ("." in tok and "/" not in tok), None, []

    m_box = re.fullmatch(rf"\\boxed\{{\s*{_NUM_RE_STR}\s*\}}\.?", line)
    if m_box:
        tok = m_box.group(1)
        fval = _parse_exact_number_token(tok)
        if fval is not None:
            return fval, ("." in tok and "/" not in tok), None, []

    m_prose = re.fullmatch(
        rf"(?:(?:the\s+)?(?:final\s+)?answer\s+is|(?:the\s+)?result\s+is|(?:final\s+)?answer|result)\s*[:\s]\s*{_NUM_RE_STR}\.?",
        line,
        flags=re.I,
    )
    if m_prose:
        tok = m_prose.group(1)
        fval = _parse_exact_number_token(tok)
        if fval is not None:
            return fval, ("." in tok and "/" not in tok), None, []

    if allowed_units:
        m_u = re.fullmatch(rf"(?:answer\s*[:\s]\s*)?{_NUM_RE_STR}\s*(%|percent|[a-zA-Z]{{1,24}})\.?", line, flags=re.I)
        if m_u and m_u.group(2).lower() in allowed_units:
            tok = m_u.group(1)
            fval = _parse_exact_number_token(tok)
            if fval is not None:
                return fval, ("." in tok and "/" not in tok), None, []

    return None, False, "Response does not match strict single-line canonical arithmetic contract.", ["invalid_numerical_answer", "formatting_violation"]


class ArithmeticVerifier(BaseVerifier):
    """Independently evaluates bounded arithmetic using exact rational ASTs and explicit approximation opt-in."""

    name = "arithmetic_ast_verifier"

    def __init__(self, tolerance: Optional[float] = None) -> None:
        self.tolerance = tolerance

    def supports(self, ctx: VerificationContext) -> bool:
        return extract_verifiable_arithmetic_exact(ctx.query) is not None

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        parsed = extract_verifiable_arithmetic_exact(ctx.query)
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

        expr_str, expected_frac = parsed
        clean_expected = _format_exact_fraction(expected_frac)
        raw_resp = (ctx.response_text or "").strip()
        lat_ms = (time.perf_counter() - t0) * 1000.0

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

        pred_frac, pred_is_decimal, err_msg, err_cats = _extract_canonical_arithmetic_answer(raw_resp, ctx.query)
        if pred_frac is None:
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

        pred_disp = _format_exact_fraction(pred_frac)
        # Never equate zero with any nonzero value under ANY tolerance!
        if (pred_frac == 0) != (expected_frac == 0):
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=True,
                semantic_verified=False,
                passed=False,
                evidence=f"Parsed expression '{expr_str}' = {clean_expected}, but model answered {pred_disp} (nonzero vs zero mismatch).",
                failure_categories=["invalid_numerical_answer"],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "extracted": pred_disp},
            )

        approx_tol_raw = ctx.constraints.get("approximate_tolerance")
        if approx_tol_raw is None and self.tolerance is not None:
            approx_tol_raw = self.tolerance

        # Exact equality succeeds under both exact & approximate contracts
        if pred_frac == expected_frac:
            return VerificationResult(
                status="VERIFIED",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=True,
                semantic_verified=True,
                passed=True,
                evidence=f"Parsed expression '{expr_str}' = {clean_expected}; extracted answer {pred_disp} matches exactly.",
                failure_categories=[],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=False,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "extracted": pred_disp},
            )

        # Explicit approximate tolerance contract requested by caller
        if approx_tol_raw is not None:
            try:
                rel_tol = Fraction(Decimal(str(approx_tol_raw)))
                if rel_tol > 0 and expected_frac != 0 and abs(pred_frac - expected_frac) <= rel_tol * abs(expected_frac):
                    return VerificationResult(
                        status="VERIFIED",
                        method=self.name,
                        scope="arithmetic_approximate",
                        format_valid=True,
                        semantic_verified=True,
                        passed=True,
                        evidence=f"Parsed expression '{expr_str}' = {clean_expected}; answer {pred_disp} matches within explicit relative tolerance {approx_tol_raw}.",
                        failure_categories=[],
                        verification_latency_ms=lat_ms,
                        uncertainty=0.05,
                        recovery_recommended=False,
                        deterministic_answer=clean_expected,
                        details={"expression": expr_str, "expected": clean_expected, "extracted": pred_disp, "relative_tolerance": float(rel_tol)},
                    )
            except Exception:
                pass

        # Non-terminating rational with finite decimal close approximation without approximate contract -> UNCERTAIN
        if (
            not _is_terminating_decimal(expected_frac)
            and pred_is_decimal
            and abs(pred_frac - expected_frac) <= Fraction(1, 100) * abs(expected_frac)
        ):
            return VerificationResult(
                status="UNCERTAIN",
                method=self.name,
                scope="arithmetic_exact",
                format_valid=True,
                semantic_verified=False,
                passed=None,
                evidence=f"Non-terminating rational '{expr_str}' = {clean_expected}; decimal approximation {pred_disp} cannot be verified exact without an explicit approximation tolerance contract.",
                failure_categories=["unsupported_verification"],
                verification_latency_ms=lat_ms,
                uncertainty=0.5,
                recovery_recommended=False,
                deterministic_answer=clean_expected,
                details={"expression": expr_str, "expected": clean_expected, "extracted": pred_disp},
            )

        return VerificationResult(
            status="INVALID",
            method=self.name,
            scope="arithmetic_exact",
            format_valid=True,
            semantic_verified=False,
            passed=False,
            evidence=f"Parsed expression '{expr_str}' = {clean_expected}, but model answered {pred_disp}.",
            failure_categories=["invalid_numerical_answer"],
            verification_latency_ms=lat_ms,
            uncertainty=0.0,
            recovery_recommended=True,
            deterministic_answer=clean_expected,
            details={"expression": expr_str, "expected": clean_expected, "extracted": pred_disp},
        )
