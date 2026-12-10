"""Independent task-specific automated evaluation engine for RouteMind."""

from __future__ import annotations

import ast
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
import operator
import re
import shutil
import subprocess
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.evaluation.dataset import BenchmarkItem

EVALUATOR_VERSION = "eval_v5"
EvaluationStatus = Literal["correct", "incorrect", "unevaluated"]

_PREFIX_RE = re.compile(
    r"^\s*(?:final\s+answer|answer|result|output|label|category|sentiment)\s*[:\-]\s*",
    re.IGNORECASE,
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)\n```\s*$",
    re.DOTALL,
)


class EvaluationResult(BaseModel):
    """Structured outcome produced by evaluating a single model response."""

    item_id: str
    category: str
    evaluation_method: str
    status: EvaluationStatus
    passed: Optional[bool] = None
    score: Optional[float] = None
    extracted_answer: Any = None
    reference_answer: Any = None
    reason: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)


def _strip_code_fence(text: str) -> tuple[str, bool]:
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip(), True
    return stripped, False


def _normalize_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = _PREFIX_RE.sub("", cleaned)
    cleaned = cleaned.strip().strip("\"'`")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.rstrip(".,;:!")
    return cleaned.strip().lower()


def _extract_numeric_value(text: str) -> Optional[float]:
    stripped = text.strip()
    if not stripped:
        return None

    boxed_matches = _BOXED_RE.findall(stripped)
    if boxed_matches:
        candidate = boxed_matches[-1].replace(",", "").strip().rstrip("%")
        try:
            val = float(candidate)
            return val if math.isfinite(val) else None
        except ValueError:
            pass

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    # Prefer explicit answer-prefixed lines from bottom up
    for line in reversed(lines):
        if _PREFIX_RE.match(line):
            after_prefix = _PREFIX_RE.sub("", line)
            nums = _NUMBER_RE.findall(after_prefix)
            if nums:
                try:
                    val = float(nums[-1].replace(",", ""))
                    return val if math.isfinite(val) else None
                except ValueError:
                    continue

    # Fall back to last number on the last non-empty line
    last_line = lines[-1]
    nums = _NUMBER_RE.findall(last_line)
    if nums:
        try:
            val = float(nums[-1].replace(",", ""))
            return val if math.isfinite(val) else None
        except ValueError:
            return None
    return None


_EVAL_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|neither|nor|isn['’]t|aren['’]t|wasn['’]t|cannot|can['’]t|won['’]t|incorrect|wrong|false)\b|!=",
    re.I,
)
_EVAL_DISJUNCTION_RE = re.compile(
    r"\b(?:or|either|versus|vs\.?|maybe|perhaps|possibly|probably|likely|unsure|uncertain|not\s+sure|approx(?:imately)?|around|roughly|guess|indeterminate|inconclusive)\b|\bmight\s+be\b|\bcould\s+be\b",
    re.I,
)
_EVAL_COUNTERFACTUAL_RE = re.compile(
    r"\b(?:should\s+have\s+been|would\s+have\s+been|could\s+have\s+been|ought\s+to\s+have\s+been|used\s+to\s+be|was\s+supposed\s+to\s+be|instead\s+of|rather\s+than)\b",
    re.I,
)
_EVAL_IS_EQ_RE = re.compile(r"\s+(?:is|equals|equal\s+to)\s+", re.I)


def _strict_eval_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key '{k}'.")
        obj[k] = v
    return obj


def _reject_eval_non_finite(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{val}'.")


def _strict_eval_parse_float(raw_num: str) -> float:
    try:
        dec = Decimal(raw_num)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid float literal '{raw_num}'.") from exc
    if not dec.is_finite() or abs(dec) > Decimal("1e308"):
        raise ValueError(f"Non-finite or overflowing JSON numeric literal '{raw_num}'.")
    return float(dec)


def _eval_simple_arith_segment(seg: str) -> Optional[float]:
    cleaned = seg.strip().rstrip(".")
    if not cleaned:
        return None
    if re.fullmatch(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", cleaned):
        try:
            v = float(cleaned.replace(",", ""))
            return v if math.isfinite(v) else None
        except ValueError:
            return None
    cleaned = cleaned.replace("×", "*").replace("÷", "/").replace("−", "-")
    if len(cleaned) > 160:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except Exception:
        return None
    bin_map: dict[type[ast.operator], Any] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    un_map: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in un_map:
            return float(un_map[type(node.op)](_ev(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in bin_map:
            l_v, r_v = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Div) and r_v == 0.0:
                raise ZeroDivisionError()
            return float(bin_map[type(node.op)](l_v, r_v))
        raise ValueError("Disallowed AST")

    try:
        res = _ev(tree)
        return res if math.isfinite(res) else None
    except Exception:
        return None


def _parse_json_payload(text: str) -> tuple[Any, bool, Optional[str]]:
    candidate, used_fence = _strip_code_fence(text)
    if not candidate:
        return None, used_fence, "Empty response"
    try:
        return (
            json.loads(
                candidate,
                object_pairs_hook=_strict_eval_pairs_hook,
                parse_constant=_reject_eval_non_finite,
                parse_float=_strict_eval_parse_float,
            ),
            used_fence,
            None,
        )
    except ValueError as exc:
        return None, used_fence, f"Invalid JSON: {exc}"


def _check_json_type(value: Any, expected_type: str) -> bool:
    t = expected_type.lower()
    if t in {"str", "string"}:
        return isinstance(value, str)
    if t in {"int", "integer"}:
        return isinstance(value, int) and not isinstance(value, bool)
    if t in {"float", "double"}:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t in {"bool", "boolean"}:
        return isinstance(value, bool)
    if t in {"list", "array"}:
        return isinstance(value, list)
    if t in {"dict", "object"}:
        return isinstance(value, dict)
    if t == "null":
        return value is None
    return False


def _evaluate_exact_match(item: BenchmarkItem, response_text: str) -> EvaluationResult:
    preserve_ws = bool(item.verification_spec.get("preserve_whitespace", False))
    pred = response_text if preserve_ws else response_text.strip()
    ref = str(item.reference_answer)
    if not preserve_ws:
        ref = ref.strip()
    passed = pred == ref
    return EvaluationResult(
        item_id=item.id,
        category=item.category,
        evaluation_method=item.evaluation_method,
        status="correct" if passed else "incorrect",
        passed=passed,
        score=1.0 if passed else 0.0,
        extracted_answer=pred,
        reference_answer=ref,
        reason=None if passed else "Response did not match reference answer exactly",
    )


def _evaluate_normalized_exact_match(
    item: BenchmarkItem, response_text: str
) -> EvaluationResult:
    pred_norm = _normalize_text(response_text)
    ref_norm = _normalize_text(str(item.reference_answer))
    acceptable_raw = item.verification_spec.get("acceptable_answers") or []
    acceptable_norms = {ref_norm} | {
        _normalize_text(str(ans)) for ans in acceptable_raw if str(ans).strip()
    }
    passed = bool(pred_norm) and pred_norm in acceptable_norms
    return EvaluationResult(
        item_id=item.id,
        category=item.category,
        evaluation_method=item.evaluation_method,
        status="correct" if passed else "incorrect",
        passed=passed,
        score=1.0 if passed else 0.0,
        extracted_answer=pred_norm,
        reference_answer=ref_norm,
        reason=None if passed else "Normalized response did not match reference answer",
    )


def _parse_eval_exact_fraction(raw_tok: Any) -> Optional[Fraction]:
    if raw_tok is None or isinstance(raw_tok, bool):
        return None
    if isinstance(raw_tok, int):
        if abs(raw_tok) > 10**18:
            return None
        return Fraction(raw_tok, 1)
    s = str(raw_tok).strip().rstrip(".").replace(",", "")
    if not s:
        return None
    m_frac = re.fullmatch(r"([-+]?\d+)\s*/\s*([-+]?\d+)", s)
    if m_frac:
        num, den = int(m_frac.group(1)), int(m_frac.group(2))
        if den == 0 or max(abs(num), abs(den)) > 10**18:
            return None
        return Fraction(num, den)
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", s):
        return None
    try:
        dec = Decimal(s)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    exp = dec.as_tuple().exponent
    if isinstance(exp, int) and (exp < -30 or exp > 30):
        return None
    frac = Fraction(dec)
    if abs(frac) > 10**18:
        return None
    return frac


def _eval_simple_arith_exact(seg: str) -> Optional[Fraction]:
    direct = _parse_eval_exact_fraction(seg)
    if direct is not None:
        return direct
    cleaned = seg.strip().rstrip(".").replace("×", "*").replace("÷", "/").replace("−", "-")
    if not cleaned or len(cleaned) > 160:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except Exception:
        return None
    bin_map: dict[type[ast.operator], Any] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    un_map: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def _ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            src_seg = ast.get_source_segment(cleaned, node) or str(node.value)
            fval = _parse_eval_exact_fraction(src_seg)
            if fval is None:
                raise ValueError("Invalid literal")
            return fval
        if isinstance(node, ast.UnaryOp) and type(node.op) in un_map:
            return un_map[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in bin_map:
            l_v, r_v = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Div) and r_v == 0:
                raise ZeroDivisionError()
            return bin_map[type(node.op)](l_v, r_v)
        raise ValueError("Disallowed AST")

    try:
        res = _ev(tree)
        if res.numerator.bit_length() > 192 or res.denominator.bit_length() > 192 or abs(res) > 10**18:
            return None
        return res
    except Exception:
        return None


def _evaluate_numeric(item: BenchmarkItem, response_text: str) -> EvaluationResult:
    ref_frac = _parse_eval_exact_fraction(item.reference_answer)
    if ref_frac is None:
        return EvaluationResult(
            item_id=item.id,
            category=item.category,
            evaluation_method=item.evaluation_method,
            status="unevaluated",
            passed=None,
            score=0.0,
            extracted_answer=None,
            reference_answer=item.reference_answer,
            reason="Non-finite or unsupported numeric reference answer",
        )
    has_explicit_tol = "tolerance" in item.verification_spec
    tol_frac = (
        Fraction(Decimal(str(item.verification_spec["tolerance"])))
        if has_explicit_tol
        else Fraction(0, 1)
    )
    ref_disp: Any = int(ref_frac.numerator) if ref_frac.denominator == 1 else item.reference_answer
    raw_resp = (response_text or "").strip()

    def _bad_num(reason_msg: str) -> EvaluationResult:
        return EvaluationResult(
            item_id=item.id,
            category=item.category,
            evaluation_method=item.evaluation_method,
            status="incorrect",
            passed=False,
            score=0.0,
            extracted_answer=None,
            reference_answer=ref_disp,
            reason=reason_msg,
            details={"evaluator_version": EVALUATOR_VERSION},
        )

    if _EVAL_NEGATION_RE.search(raw_resp):
        return _bad_num("Response contains negation contradicting numeric result")

    if _EVAL_DISJUNCTION_RE.search(raw_resp) or _EVAL_COUNTERFACTUAL_RE.search(raw_resp):
        return _bad_num("Response contains hedging, disjunction, counterfactual, or ambiguous numerical alternatives")

    lines = [ln.strip() for ln in raw_resp.splitlines() if ln.strip()]
    if not lines:
        return _bad_num("Empty numeric response")

    # Validate equations (`=` or relational `is`/`equals`) across all lines
    for ln in lines:
        body = re.sub(
            r"^(?:step\s*\d+|(?:the\s+)?(?:final\s+)?answer(?:\s+is)?|(?:the\s+)?result(?:\s+is)?)\s*[:\-]\s*",
            "",
            ln,
            flags=re.I,
        ).strip()
        if "=" in body:
            segs = [s.strip() for s in body.split("=")]
            vals = [_eval_simple_arith_exact(s) for s in segs]
            if len(segs) < 2 or any(v is None for v in vals):
                return _bad_num(f"Malformed or non-numeric equation in line: '{ln}'")
            base_v = vals[0]
            assert base_v is not None
            for rv in vals[1:]:
                if rv is None or (rv == 0) != (base_v == 0):
                    return _bad_num(f"Mathematically false equation in response: '{ln}'")
                if has_explicit_tol and tol_frac > 0:
                    lim = min(tol_frac, abs(base_v) / 2) if base_v != 0 else Fraction(0, 1)
                    if abs(rv - base_v) > lim:
                        return _bad_num(f"Mathematically false equation in response: '{ln}'")
                elif rv != base_v:
                    return _bad_num(f"Mathematically false equation in response: '{ln}'")
        elif _EVAL_IS_EQ_RE.search(body):
            rel_parts = _EVAL_IS_EQ_RE.split(body, maxsplit=1)
            if len(rel_parts) == 2:
                lhs, rhs = rel_parts[0].strip(), rel_parts[1].strip()
                rhs_val = _eval_simple_arith_exact(rhs)
                lhs_val = _eval_simple_arith_exact(lhs)
                if rhs_val is not None and lhs_val is not None:
                    if (lhs_val == 0) != (rhs_val == 0) or abs(lhs_val - rhs_val) > tol_frac:
                        return _bad_num(f"Mathematically false relational claim in response: '{ln}'")

    # Reject conflicting standalone bare numbers in preceding lines (e.g., "6\n5")
    if len(lines) > 1:
        for prior_ln in lines[:-1]:
            if re.fullmatch(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?\.?", prior_ln):
                pval = _parse_eval_exact_fraction(prior_ln)
                if pval is not None and pval != ref_frac and abs(pval - ref_frac) > tol_frac:
                    return _bad_num(f"Conflicting candidate numerical value '{prior_ln}' across lines")

    # Reject unsolicited units or '%' (both spaced "5 kg" and attached "5kg"), allowing `1e-10` scientific notation
    spec_unit = item.verification_spec.get("unit")
    prompt_low = (item.prompt or "").lower()
    allows_unit = bool(spec_unit) or bool(re.search(r"%|percent|\b(?:kg|meters?|dollars?|hours?|apples?)\b", prompt_low))
    last_line = lines[-1]
    conclusion = last_line.split("=")[-1] if "=" in last_line else last_line
    conclusion_clean = _BOXED_RE.sub(r"\1", _PREFIX_RE.sub("", conclusion)).strip()
    if not allows_unit:
        concl_unit_scan = re.sub(r"([-+]?\d+(?:,\d{3})*(?:\.\d+)?)[eE][+-]?\d+", r"\1", conclusion_clean)
        if re.search(r"\d\s*%", concl_unit_scan):
            return _bad_num("Unsolicited '%' unit attached to dimensionless numeric answer")
        if re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*[a-zA-Z]{1,24}\b", concl_unit_scan):
            return _bad_num("Unsolicited unit/word attached to dimensionless numeric answer")

    concl_nums: list[Fraction] = []
    for tok in re.findall(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?|[-+]?\d+\s*/\s*[-+]?\d+", conclusion_clean):
        fval = _parse_eval_exact_fraction(tok)
        if fval is not None and not any(
            (fval == prev) or (has_explicit_tol and tol_frac > 0 and (fval == 0) == (prev == 0) and abs(fval - prev) <= tol_frac)
            for prev in concl_nums
        ):
            concl_nums.append(fval)
    if len(concl_nums) > 1:
        return _bad_num(f"Ambiguous or conflicting candidate values in numeric answer: {[str(c) for c in concl_nums]}")

    # Prefer exact conclusion token over approximate float
    pred_frac: Optional[Fraction] = None
    if len(concl_nums) == 1:
        pred_frac = concl_nums[0]
    else:
        raw_flt = _extract_numeric_value(raw_resp)
        if raw_flt is not None:
            pred_frac = _parse_eval_exact_fraction(str(raw_flt))
    if pred_frac is None:
        return _bad_num("Could not extract a numeric value from response")

    # Strict zero-nonzero distinction + exact vs explicit tolerance grading
    if (pred_frac == 0) != (ref_frac == 0):
        passed = False
    elif pred_frac == ref_frac:
        passed = True
    elif has_explicit_tol and tol_frac > 0:
        eff_lim = min(tol_frac, abs(ref_frac) / 2) if ref_frac != 0 else Fraction(0, 1)
        passed = abs(pred_frac - ref_frac) <= eff_lim
    else:
        passed = False

    extracted_out: Any = int(pred_frac.numerator) if pred_frac.denominator == 1 else str(pred_frac if pred_frac.denominator != 1 else int(pred_frac.numerator))
    return EvaluationResult(
        item_id=item.id,
        category=item.category,
        evaluation_method=item.evaluation_method,
        status="correct" if passed else "incorrect",
        passed=passed,
        score=1.0 if passed else 0.0,
        extracted_answer=extracted_out,
        reference_answer=ref_disp,
        reason=None if passed else f"Numeric mismatch: extracted {pred_frac}, expected {ref_frac}",
        details={"tolerance": float(tol_frac), "evaluator_version": EVALUATOR_VERSION},
    )


def _evaluate_classification(
    item: BenchmarkItem, response_text: str
) -> EvaluationResult:
    allowed = [str(lbl) for lbl in item.verification_spec.get("allowed_labels", [])]
    ref_norm = _normalize_text(str(item.reference_answer))
    norm_to_orig = {_normalize_text(lbl): lbl for lbl in allowed}

    lines = [line.strip() for line in response_text.splitlines() if line.strip()]
    extracted_norm: Optional[str] = None
    raw_low = (response_text or "").lower()

    negated_any = any(
        re.search(
            rf"\b(?:not|never|no|neither|nor|isn['’]t|wasn['’]t|aren['’]t)\s+(?:a\s+|an\s+|the\s+)?{re.escape(norm_lbl)}\b",
            raw_low,
        )
        for norm_lbl in norm_to_orig
    )
    hedged_or_ambiguous = (
        bool(_EVAL_DISJUNCTION_RE.search(raw_low))
        or bool(_EVAL_COUNTERFACTUAL_RE.search(raw_low))
        or bool(_EVAL_NEGATION_RE.search(raw_low))
        or bool(re.search(r"\b(?:cannot\s+determine|unable\s+to|do\s+not\s+(?:answer|say|output|classify))\b", raw_low))
    )
    all_matched = [
        norm_lbl
        for norm_lbl in norm_to_orig
        if re.search(rf"\b{re.escape(norm_lbl)}\b", raw_low)
    ]

    if not negated_any and not hedged_or_ambiguous and len(all_matched) <= 1:
        # 1. Exact/normalized full response match
        full_norm = _normalize_text(response_text)
        if full_norm in norm_to_orig:
            extracted_norm = full_norm
        elif lines:
            # 2. Check last line normalized or single label match when unique across full output
            last_norm = _normalize_text(lines[-1])
            if last_norm in norm_to_orig:
                extracted_norm = last_norm
            elif len(all_matched) == 1:
                extracted_norm = all_matched[0]

    if extracted_norm is None:
        return EvaluationResult(
            item_id=item.id,
            category=item.category,
            evaluation_method=item.evaluation_method,
            status="incorrect",
            passed=False,
            score=0.0,
            extracted_answer=None,
            reference_answer=item.reference_answer,
            reason="Response did not unambiguously predict one of the allowed labels",
            details={"allowed_labels": allowed},
        )

    passed = extracted_norm == ref_norm
    return EvaluationResult(
        item_id=item.id,
        category=item.category,
        evaluation_method=item.evaluation_method,
        status="correct" if passed else "incorrect",
        passed=passed,
        score=1.0 if passed else 0.0,
        extracted_answer=norm_to_orig[extracted_norm],
        reference_answer=item.reference_answer,
        reason=None if passed else f"Predicted '{norm_to_orig[extracted_norm]}', expected '{item.reference_answer}'",
        details={"allowed_labels": allowed},
    )


def _evaluate_json_valid(item: BenchmarkItem, response_text: str) -> EvaluationResult:
    parsed, used_fence, err = _parse_json_payload(response_text)
    if err is not None:
        return EvaluationResult(
            item_id=item.id,
            category=item.category,
            evaluation_method=item.evaluation_method,
            status="incorrect",
            passed=False,
            score=0.0,
            extracted_answer=None,
            reference_answer=item.reference_answer,
            reason=err,
            details={"used_markdown_fence": used_fence},
        )
    return EvaluationResult(
        item_id=item.id,
        category=item.category,
        evaluation_method=item.evaluation_method,
        status="correct",
        passed=True,
        score=1.0,
        extracted_answer=parsed,
        reference_answer=item.reference_answer,
        details={"used_markdown_fence": used_fence},
    )


def _values_match(actual: Any, expected: Any, case_insensitive: bool) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and actual is expected
    if isinstance(expected, str) and isinstance(actual, str) and case_insensitive:
        return actual.strip().lower() == expected.strip().lower()
    if isinstance(expected, float) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        return abs(float(actual) - expected) <= 1e-6
    if isinstance(expected, int) and not isinstance(expected, bool):
        return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            return False
        return all(_values_match(a, e, case_insensitive) for a, e in zip(actual, expected))
    if isinstance(expected, dict) and isinstance(actual, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(
            _values_match(actual[k], expected[k], case_insensitive) for k in expected
        )
    return actual == expected


def _evaluate_structured_json_fields(
    item: BenchmarkItem, response_text: str
) -> EvaluationResult:
    parsed, used_fence, err = _parse_json_payload(response_text)
    if err is not None:
        return EvaluationResult(
            item_id=item.id,
            category=item.category,
            evaluation_method=item.evaluation_method,
            status="incorrect",
            passed=False,
            score=0.0,
            extracted_answer=None,
            reference_answer=item.reference_answer,
            reason=err,
            details={"used_markdown_fence": used_fence},
        )

    if not isinstance(parsed, dict):
        return EvaluationResult(
            item_id=item.id,
            category=item.category,
            evaluation_method=item.evaluation_method,
            status="incorrect",
            passed=False,
            score=0.0,
            extracted_answer=parsed,
            reference_answer=item.reference_answer,
            reason=f"Expected JSON object (dict), got {type(parsed).__name__}",
            details={"used_markdown_fence": used_fence},
        )

    spec = item.verification_spec
    prompt_low = (item.prompt or "").lower()
    disallow_fence = (
        bool(spec.get("disallow_markdown_fence", False))
        or "strict json only" in prompt_low
        or "valid json only" in prompt_low
        or "no markdown" in prompt_low
        or "without markdown" in prompt_low
    )
    if disallow_fence and used_fence:
        return EvaluationResult(
            item_id=item.id,
            category=item.category,
            evaluation_method=item.evaluation_method,
            status="incorrect",
            passed=False,
            score=0.0,
            extracted_answer=parsed,
            reference_answer=item.reference_answer,
            reason="Markdown code fence disallowed by strict JSON prompt/spec",
            details={"used_markdown_fence": used_fence, "evaluator_version": EVALUATOR_VERSION},
        )

    required_keys = list(spec.get("required_keys", []))
    expected_types: dict[str, str] = dict(spec.get("expected_types", {}))
    expected_values: dict[str, Any] = dict(spec.get("expected_values", {}))
    case_insensitive = bool(spec.get("case_insensitive_strings", True))
    expected_json_schema = spec.get("expected_json_schema")

    schema_issues: list[str] = []
    if isinstance(expected_json_schema, dict):
        from backend.verification.structured_json import (
            InvalidJsonSchemaError,
            validate_value_against_json_schema,
        )
        try:
            schema_issues, schema_inconclusive = validate_value_against_json_schema(parsed, expected_json_schema)
            if schema_inconclusive:
                schema_issues.append(f"schema validation inconclusive: {schema_inconclusive}")
        except InvalidJsonSchemaError as exc:
            schema_issues.append(f"invalid expected_json_schema: {exc}")

    missing_keys = [k for k in required_keys if k not in parsed]
    type_mismatches: dict[str, str] = {}
    for key, exp_type in expected_types.items():
        if key in parsed and not _check_json_type(parsed[key], exp_type):
            type_mismatches[key] = f"expected {exp_type}, got {type(parsed[key]).__name__}"

    value_mismatches: dict[str, dict[str, Any]] = {}
    for key, exp_val in expected_values.items():
        if key not in parsed:
            if key not in missing_keys:
                missing_keys.append(key)
        elif not _values_match(parsed[key], exp_val, case_insensitive):
            value_mismatches[key] = {"expected": exp_val, "actual": parsed[key]}

    passed = not missing_keys and not type_mismatches and not value_mismatches and not schema_issues
    reasons: list[str] = []
    if missing_keys:
        reasons.append(f"missing keys: {missing_keys}")
    if type_mismatches:
        reasons.append(f"type mismatches: {type_mismatches}")
    if value_mismatches:
        reasons.append(f"value mismatches: {list(value_mismatches.keys())}")
    if schema_issues:
        reasons.extend(schema_issues)

    return EvaluationResult(
        item_id=item.id,
        category=item.category,
        evaluation_method=item.evaluation_method,
        status="correct" if passed else "incorrect",
        passed=passed,
        score=1.0 if passed else 0.0,
        extracted_answer=parsed,
        reference_answer=item.reference_answer,
        reason="; ".join(reasons) if reasons else None,
        details={
            "used_markdown_fence": used_fence,
            "missing_keys": missing_keys,
            "type_mismatches": type_mismatches,
            "value_mismatches": value_mismatches,
            "schema_issues": schema_issues,
            "evaluator_version": EVALUATOR_VERSION,
        },
    )


def _static_inspect_python_code(
    code_text: str, function_name: str
) -> dict[str, Any]:
    """Perform safe AST-only inspection without executing any model-generated code."""
    cleaned_code, used_fence = _strip_code_fence(code_text)
    if not cleaned_code:
        return {
            "syntax_valid": False,
            "function_found": False,
            "used_markdown_fence": used_fence,
            "syntax_error": "Empty code response",
        }
    try:
        tree = ast.parse(cleaned_code)
    except SyntaxError as exc:
        return {
            "syntax_valid": False,
            "function_found": False,
            "used_markdown_fence": used_fence,
            "syntax_error": f"{exc.msg} (line {exc.lineno})",
        }

    fn_found = any(
        isinstance(node, ast.FunctionDef) and node.name == function_name
        for node in ast.walk(tree)
    )
    return {
        "syntax_valid": True,
        "function_found": fn_found,
        "used_markdown_fence": used_fence,
        "syntax_error": None,
    }


def _run_code_in_docker_sandbox(
    code_text: str,
    function_name: str,
    test_cases: list[dict[str, Any]],
    timeout_s: float = 10.0,
) -> Optional[tuple[bool, dict[str, Any]]]:
    """Attempt execution inside an isolated Docker container if Docker is available.

    Returns None if Docker cannot be used so the caller can mark the example unevaluated
    without ever falling back to host execution.
    """
    docker_exe = shutil.which("docker")
    if docker_exe is None:
        return None

    cleaned_code, _ = _strip_code_fence(code_text)
    harness = (
        "import json, sys\n"
        f"code = {json.dumps(cleaned_code)}\n"
        f"fn_name = {json.dumps(function_name)}\n"
        f"cases = {json.dumps(test_cases)}\n"
        "ns = {}\n"
        "exec(compile(code, '<candidate>', 'exec'), ns)\n"
        "fn = ns[fn_name]\n"
        "failures = []\n"
        "for idx, tc in enumerate(cases):\n"
        "    actual = fn(*tc['args'])\n"
        "    if actual != tc['expected']:\n"
        "        failures.append({'case': idx, 'expected': tc['expected'], 'actual': actual})\n"
        "print(json.dumps({'passed': len(failures) == 0, 'failures': failures}))\n"
    )
    cmd = [
        docker_exe,
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--memory=128m",
        "--cpus=0.5",
        "--pids-limit=32",
        "-i",
        "python:3.12-slim",
        "python",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=harness,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None

    if proc.returncode != 0:
        # Distinguish container infrastructure error vs Python runtime error in candidate code
        stderr_lower = proc.stderr.lower()
        if "docker" in stderr_lower or "daemon" in stderr_lower or "cannot connect" in stderr_lower:
            return None
        return False, {"sandbox": "docker", "stderr": proc.stderr.strip()[:500]}

    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        return bool(out.get("passed")), {
            "sandbox": "docker",
            "failures": out.get("failures", []),
        }
    except (ValueError, IndexError):
        return False, {"sandbox": "docker", "stdout": proc.stdout.strip()[:500]}


def _evaluate_code_test_cases(
    item: BenchmarkItem,
    response_text: str,
    allow_docker_sandbox: bool = False,
) -> EvaluationResult:
    fn_name = str(item.verification_spec["function_name"])
    test_cases = list(item.verification_spec["test_cases"])
    static_info = _static_inspect_python_code(response_text, fn_name)

    if allow_docker_sandbox:
        sandbox_outcome = _run_code_in_docker_sandbox(
            response_text, fn_name, test_cases
        )
        if sandbox_outcome is not None:
            passed, sandbox_details = sandbox_outcome
            return EvaluationResult(
                item_id=item.id,
                category=item.category,
                evaluation_method=item.evaluation_method,
                status="correct" if passed else "incorrect",
                passed=passed,
                score=1.0 if passed else 0.0,
                extracted_answer=response_text.strip(),
                reference_answer=item.reference_answer,
                reason=None if passed else "One or more sandbox test cases failed",
                details={**static_info, **sandbox_details, "execution_deferred": False},
            )

    return EvaluationResult(
        item_id=item.id,
        category=item.category,
        evaluation_method=item.evaluation_method,
        status="unevaluated",
        passed=None,
        score=None,
        extracted_answer=None,
        reference_answer=item.reference_answer,
        reason=(
            "Deferred: no isolated container sandbox available/enabled; "
            "model-generated code is not executed on host"
        ),
        details={**static_info, "execution_deferred": True, "test_case_count": len(test_cases)},
    )


def evaluate_response(
    item: BenchmarkItem,
    response_text: str,
    allow_docker_sandbox: bool = False,
) -> EvaluationResult:
    """Evaluate a completed model response independently of the inference engine."""
    method = item.evaluation_method
    if method == "exact_match":
        return _evaluate_exact_match(item, response_text)
    if method == "normalized_exact_match":
        return _evaluate_normalized_exact_match(item, response_text)
    if method == "numeric":
        return _evaluate_numeric(item, response_text)
    if method == "classification":
        return _evaluate_classification(item, response_text)
    if method == "json_valid":
        return _evaluate_json_valid(item, response_text)
    if method == "structured_json_fields":
        return _evaluate_structured_json_fields(item, response_text)
    if method == "code_test_cases":
        return _evaluate_code_test_cases(
            item, response_text, allow_docker_sandbox=allow_docker_sandbox
        )
    raise ValueError(f"Unsupported evaluation method: {method}")
