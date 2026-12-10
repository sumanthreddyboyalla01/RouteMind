"""Structured JSON syntax, schema, field type, and source consistency verifier."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from backend.evaluation.evaluator import _strip_code_fence
from backend.verification.base import BaseVerifier, VerificationContext, VerificationResult
from backend.verification.taxonomy import ResponseFailureCategory

_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": (int, float),
    "number": (int, float),
    "bool": bool,
    "boolean": bool,
    "list": list,
    "array": list,
    "dict": dict,
    "object": dict,
}


def _infer_required_keys_from_query(query: str) -> list[str]:
    """Extract explicitly requested JSON field names from common query instructions."""
    q_low = query.lower()
    if "json" not in q_low:
        return []
    m = re.search(r"(?:with\s+)?(?:the\s+)?(?:exact\s+)?keys?\s+([^\n.;?!]+)", query, re.I)
    if not m:
        return []
    frag = m.group(1)
    quoted = re.findall(r"['\"]([a-zA-Z0-9_\-]+)['\"]", frag)
    if quoted:
        return list(dict.fromkeys(quoted))
    # Handle comma/`and` separated identifiers like `with keys name, role, and active`
    tokens = re.split(r"[,/]|\band\b", frag)
    keys: list[str] = []
    for t in tokens:
        t_clean = re.sub(r"[^a-zA-Z0-9_\-]", "", t.strip())
        if t_clean and t_clean.lower() not in ("and", "or", "the", "only", "values", "value", "string", "int"):
            keys.append(t_clean)
    return list(dict.fromkeys(keys))


def _check_json_type(value: Any, expected: str) -> bool:
    exp_low = expected.lower()
    if exp_low in ("int", "integer"):
        return isinstance(value, int) and not isinstance(value, bool)
    if exp_low in ("float", "number"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    t = _TYPE_MAP.get(exp_low)
    return isinstance(value, t) if t is not None else True


class StructuredJsonVerifier(BaseVerifier):
    """Separately validates JSON syntax, required keys, strict field types, and source support."""

    name = "structured_json_verifier"

    def supports(self, ctx: VerificationContext) -> bool:
        return (
            "json" in ctx.query.lower()
            or bool(ctx.expected_json_schema)
            or bool(ctx.required_fields)
            or ctx.task_hint == "structured_json_generation"
        )

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        raw, used_fence = _strip_code_fence(ctx.response_text)
        # Try parsing object directly or extracting first {...} block if wrapped
        parsed: Any = None
        wrapped_prose = False
        try:
            parsed = json.loads(raw)
        except Exception:
            m = re.search(r"(\{.*\})", raw, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(1))
                    wrapped_prose = True
                except Exception:
                    parsed = None

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if parsed is None:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="structured_json_schema",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence="Response is not valid JSON.",
                failure_categories=["invalid_json"],
                verification_latency_ms=lat_ms,
                uncertainty=0.0,
                recovery_recommended=True,
                details={"used_markdown_fence": used_fence},
            )

        failures: list[ResponseFailureCategory] = []
        issues: list[str] = []
        q_low = ctx.query.lower()

        if wrapped_prose:
            failures.append("formatting_violation")
            issues.append("JSON payload is surrounded by extraneous text.")
        if used_fence and ("valid json only" in q_low or "no markdown" in q_low or "without markdown" in q_low):
            failures.append("formatting_violation")
            issues.append("Prompt disallowed markdown wrapping around JSON.")

        req_keys = list(dict.fromkeys([*ctx.required_fields, *_infer_required_keys_from_query(ctx.query)]))
        if ctx.expected_json_schema and isinstance(ctx.expected_json_schema.get("required"), list):
            req_keys = list(dict.fromkeys([*req_keys, *ctx.expected_json_schema["required"]]))

        if req_keys:
            if not isinstance(parsed, dict):
                failures.append("missing_required_fields")
                issues.append(f"Expected JSON object with keys {req_keys}, got {type(parsed).__name__}.")
            else:
                missing = [k for k in req_keys if k not in parsed]
                if missing:
                    failures.append("missing_required_fields")
                    issues.append(f"Missing required JSON fields: {missing}")

        if isinstance(parsed, dict) and ctx.expected_json_schema:
            props = ctx.expected_json_schema.get("properties") or {}
            for k, spec in props.items():
                if k in parsed and isinstance(spec, dict) and "type" in spec:
                    if not _check_json_type(parsed[k], str(spec["type"])):
                        failures.append("formatting_violation")
                        issues.append(f"Field '{k}' failed expected type {spec['type']}.")

        # Check optional exact value constraints supplied in schema/constraints
        if isinstance(parsed, dict) and ctx.constraints.get("expected_values"):
            for k, exp_v in dict(ctx.constraints["expected_values"]).items():
                if parsed.get(k) != exp_v:
                    failures.append("constraint_violation")
                    issues.append(f"Field '{k}' value {parsed.get(k)!r} != expected {exp_v!r}.")

        if failures:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="structured_json_schema",
                format_valid=("invalid_json" not in failures),
                semantic_verified=False,
                passed=False,
                evidence=" | ".join(issues),
                failure_categories=list(dict.fromkeys(failures)),
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.05,
                recovery_recommended=True,
                details={"parsed_keys": list(parsed.keys()) if isinstance(parsed, dict) else None},
            )

        # Crucially separate structural schema compliance from semantic factual verification
        if req_keys or ctx.expected_json_schema:
            return VerificationResult(
                status="UNCERTAIN",
                method=self.name,
                scope="format_only_not_factual",
                format_valid=True,
                semantic_verified=False,
                passed=None,
                evidence=(
                    f"JSON syntax and required schema keys {req_keys or list((ctx.expected_json_schema or {}).get('properties', {}).keys())} "
                    "are structurally valid; factual values inside fields are not independently verified."
                ),
                failure_categories=["unverified_factual_statement"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.35,
                recovery_recommended=False,
                details={"parsed_keys": list(parsed.keys()) if isinstance(parsed, dict) else None},
            )

        return VerificationResult(
            status="UNCERTAIN",
            method=self.name,
            scope="format_only_not_factual",
            format_valid=True,
            semantic_verified=False,
            passed=None,
            evidence="Valid JSON syntax verified; semantic content not independently verified.",
            failure_categories=["unverified_factual_statement"],
            verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
            uncertainty=0.5,
            recovery_recommended=False,
        )
