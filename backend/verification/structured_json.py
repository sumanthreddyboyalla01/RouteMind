"""Structured JSON syntax, schema, field type, and source consistency verifier."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any, Optional

from backend.evaluation.evaluator import _strip_code_fence
from backend.verification.base import BaseVerifier, VerificationContext, VerificationResult
from backend.verification.taxonomy import ResponseFailureCategory

_VALID_JSON_SCHEMA_TYPES = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null", "str", "int", "float", "list", "dict", "bool"}
)
_MAX_SCHEMA_DEPTH = 16
_MAX_SCHEMA_NODES = 256
_MAX_PATTERN_LEN = 200


class InvalidJsonSchemaError(ValueError):
    """Raised when caller-supplied expected_json_schema is malformed or uses forbidden features."""


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key '{k}' is forbidden under strict JSON validation.")
        obj[k] = v
    return obj


def _reject_non_finite_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{val}' is invalid.")


def strict_json_loads(raw_text: str) -> Any:
    """Parse strict RFC-8259 JSON rejecting duplicate keys and non-finite NaN/Infinity literals."""
    return json.loads(
        raw_text,
        object_pairs_hook=_strict_pairs_hook,
        parse_constant=_reject_non_finite_constant,
    )


def strict_value_equals(a: Any, b: Any) -> bool:
    """Strict equality where Python bool NEVER equals int/float (True != 1, False != 0)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_value_equals(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_value_equals(a[k], b[k]) for k in a)
    return a == b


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
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if exp_low in ("str", "string"):
        return isinstance(value, str)
    if exp_low in ("bool", "boolean"):
        return isinstance(value, bool)
    if exp_low in ("list", "array"):
        return isinstance(value, list)
    if exp_low in ("dict", "object"):
        return isinstance(value, dict)
    if exp_low == "null":
        return value is None
    return False


def _resolve_local_ref(ref: str, root: dict[str, Any]) -> Any:
    """Resolve ONLY local JSON Pointer refs (`#/$defs/...`, `#/definitions/...`), forbidding remote URIs."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise InvalidJsonSchemaError(f"Only local '#/' $ref targets are permitted; got {ref!r}.")
    parts = [p.replace("~1", "/").replace("~0", "~") for p in ref[2:].split("/")]
    cur: Any = root
    for p in parts:
        if not isinstance(cur, dict) or p not in cur:
            raise InvalidJsonSchemaError(f"Unresolvable local $ref pointer {ref!r}.")
        cur = cur[p]
    return cur


def validate_json_schema_spec(schema: Any, *, root: Optional[dict[str, Any]] = None) -> None:
    """Validate structure, types, regexes, bounds, and local-only $refs of caller JSON Schema."""
    if not isinstance(schema, dict):
        raise InvalidJsonSchemaError("expected_json_schema must be a JSON object dictionary.")
    root_schema = root or schema
    node_count = 0

    def _walk(node: Any, depth: int) -> None:
        nonlocal node_count
        if depth > _MAX_SCHEMA_DEPTH:
            raise InvalidJsonSchemaError(f"JSON Schema exceeded maximum nesting depth ({_MAX_SCHEMA_DEPTH}).")
        node_count += 1
        if node_count > _MAX_SCHEMA_NODES:
            raise InvalidJsonSchemaError(f"JSON Schema exceeded maximum node count ({_MAX_SCHEMA_NODES}).")
        if isinstance(node, bool):
            return
        if not isinstance(node, dict):
            raise InvalidJsonSchemaError(f"Invalid JSON Schema node type {type(node).__name__}.")

        if "$ref" in node:
            target = _resolve_local_ref(node["$ref"], root_schema)
            if not isinstance(target, (dict, bool)):
                raise InvalidJsonSchemaError("Local $ref must point to a valid schema object.")

        if "type" in node:
            t_spec = node["type"]
            t_list = t_spec if isinstance(t_spec, list) else [t_spec]
            if not t_list or not all(isinstance(t, str) and t.lower() in _VALID_JSON_SCHEMA_TYPES for t in t_list):
                raise InvalidJsonSchemaError(f"Unsupported or invalid JSON Schema type {t_spec!r}.")

        for num_kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
            if num_kw in node:
                nv = node[num_kw]
                if isinstance(nv, bool) or not isinstance(nv, (int, float)) or not math.isfinite(float(nv)):
                    raise InvalidJsonSchemaError(f"Schema keyword '{num_kw}' requires a finite number.")
                if num_kw == "multipleOf" and float(nv) <= 0.0:
                    raise InvalidJsonSchemaError("Schema keyword 'multipleOf' must be > 0.")

        for int_kw in ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"):
            if int_kw in node:
                iv = node[int_kw]
                if isinstance(iv, bool) or not isinstance(iv, int) or iv < 0:
                    raise InvalidJsonSchemaError(f"Schema keyword '{int_kw}' requires a non-negative integer.")

        if "pattern" in node:
            pat = node["pattern"]
            if not isinstance(pat, str) or len(pat) > _MAX_PATTERN_LEN:
                raise InvalidJsonSchemaError(f"Schema 'pattern' must be a string <= {_MAX_PATTERN_LEN} chars.")
            try:
                re.compile(pat)
            except re.error as exc:
                raise InvalidJsonSchemaError(f"Invalid regex pattern in schema: {exc}") from exc

        if "required" in node:
            req = node["required"]
            if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
                raise InvalidJsonSchemaError("Schema 'required' must be a list of strings.")

        if "properties" in node:
            props = node["properties"]
            if not isinstance(props, dict):
                raise InvalidJsonSchemaError("Schema 'properties' must be an object.")
            for p_name, sub in props.items():
                if not isinstance(p_name, str):
                    raise InvalidJsonSchemaError("Schema property names must be strings.")
                _walk(sub, depth + 1)

        if "additionalProperties" in node:
            _walk(node["additionalProperties"], depth + 1)

        if "items" in node:
            items = node["items"]
            if isinstance(items, list):
                for sub in items:
                    _walk(sub, depth + 1)
            else:
                _walk(items, depth + 1)

        for defs_kw in ("$defs", "definitions"):
            if defs_kw in node:
                defs = node[defs_kw]
                if not isinstance(defs, dict):
                    raise InvalidJsonSchemaError(f"Schema '{defs_kw}' must be an object.")
                for sub in defs.values():
                    _walk(sub, depth + 1)

        for comb_kw in ("allOf", "anyOf", "oneOf"):
            if comb_kw in node:
                comb = node[comb_kw]
                if not isinstance(comb, list) or not comb:
                    raise InvalidJsonSchemaError(f"Schema '{comb_kw}' must be a non-empty list.")
                for sub in comb:
                    _walk(sub, depth + 1)

        if "not" in node:
            _walk(node["not"], depth + 1)

    _walk(schema, 0)


def _validate_against_schema(
    value: Any,
    schema: Any,
    root: dict[str, Any],
    path: str,
    failures: list[ResponseFailureCategory],
    issues: list[str],
    *,
    visited_refs: frozenset[tuple[int, str]] = frozenset(),
    depth: int = 0,
) -> None:
    if depth > _MAX_SCHEMA_DEPTH + 4:
        failures.append("formatting_violation")
        issues.append(f"{path}: exceeded schema validation recursion depth.")
        return
    if schema is True:
        return
    if schema is False:
        failures.append("formatting_violation")
        issues.append(f"{path}: value disallowed by false schema.")
        return
    if not isinstance(schema, dict):
        return

    if "$ref" in schema:
        ref = schema["$ref"]
        guard_key = (id(value), ref)
        if guard_key in visited_refs:
            failures.append("formatting_violation")
            issues.append(f"{path}: cyclic $ref '{ref}'.")
            return
        target = _resolve_local_ref(ref, root)
        _validate_against_schema(
            value,
            target,
            root,
            path,
            failures,
            issues,
            visited_refs=visited_refs | {guard_key},
            depth=depth + 1,
        )

    if "type" in schema:
        t_spec = schema["type"]
        t_list = t_spec if isinstance(t_spec, list) else [t_spec]
        if not any(_check_json_type(value, str(t)) for t in t_list):
            failures.append("formatting_violation")
            issues.append(f"{path}: expected type {t_spec!r}, got {type(value).__name__}.")
            return

    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(strict_value_equals(value, opt) for opt in schema["enum"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: value {value!r} not in allowed enum.")

    if "const" in schema:
        if not strict_value_equals(value, schema["const"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: value {value!r} != const {schema['const']!r}.")

    # Numeric constraints (bool never treated as int/number)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if "minimum" in schema and fval < float(schema["minimum"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: {value} < minimum {schema['minimum']}.")
        if "exclusiveMinimum" in schema and fval <= float(schema["exclusiveMinimum"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}.")
        if "maximum" in schema and fval > float(schema["maximum"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: {value} > maximum {schema['maximum']}.")
        if "exclusiveMaximum" in schema and fval >= float(schema["exclusiveMaximum"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: {value} >= exclusiveMaximum {schema['exclusiveMaximum']}.")
        if "multipleOf" in schema:
            step = float(schema["multipleOf"])
            rem = math.remainder(fval, step)
            if abs(rem) > 1e-9:
                failures.append("constraint_violation")
                issues.append(f"{path}: {value} is not a multiple of {step}.")

    # String constraints
    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}.")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: string length {len(value)} > maxLength {schema['maxLength']}.")
        if "pattern" in schema and len(value) <= 16_384:
            if not re.search(str(schema["pattern"]), value):
                failures.append("constraint_violation")
                issues.append(f"{path}: string did not match pattern {schema['pattern']!r}.")

    # Array constraints
    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: array length {len(value)} < minItems {schema['minItems']}.")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: array length {len(value)} > maxItems {schema['maxItems']}.")
        if schema.get("uniqueItems") is True:
            for i in range(len(value)):
                for j in range(i + 1, len(value)):
                    if strict_value_equals(value[i], value[j]):
                        failures.append("constraint_violation")
                        issues.append(f"{path}: duplicate array items violate uniqueItems.")
                        break
        if "items" in schema:
            items_spec = schema["items"]
            if isinstance(items_spec, list):
                for idx, sub_schema in enumerate(items_spec):
                    if idx < len(value):
                        _validate_against_schema(
                            value[idx], sub_schema, root, f"{path}[{idx}]", failures, issues,
                            visited_refs=visited_refs, depth=depth + 1,
                        )
            else:
                for idx, elem in enumerate(value):
                    _validate_against_schema(
                        elem, items_spec, root, f"{path}[{idx}]", failures, issues,
                        visited_refs=visited_refs, depth=depth + 1,
                    )

    # Object constraints
    if isinstance(value, dict):
        if "minProperties" in schema and len(value) < int(schema["minProperties"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: object properties count < minProperties {schema['minProperties']}.")
        if "maxProperties" in schema and len(value) > int(schema["maxProperties"]):
            failures.append("constraint_violation")
            issues.append(f"{path}: object properties count > maxProperties {schema['maxProperties']}.")

        req = schema.get("required") or []
        missing = [k for k in req if k not in value]
        if missing:
            failures.append("missing_required_fields")
            issues.append(f"{path}: missing required keys {missing}.")

        props = schema.get("properties") or {}
        for k, sub_schema in props.items():
            if k in value:
                _validate_against_schema(
                    value[k], sub_schema, root, f"{path}.{k}", failures, issues,
                    visited_refs=visited_refs, depth=depth + 1,
                )

        if "additionalProperties" in schema:
            ap = schema["additionalProperties"]
            extras = [k for k in value.keys() if k not in props]
            if ap is False and extras:
                failures.append("constraint_violation")
                issues.append(f"{path}: unexpected additionalProperties {extras}.")
            elif isinstance(ap, dict):
                for k in extras:
                    _validate_against_schema(
                        value[k], ap, root, f"{path}.{k}", failures, issues,
                        visited_refs=visited_refs, depth=depth + 1,
                    )

    # Combinators
    if "allOf" in schema:
        for idx, sub in enumerate(schema["allOf"]):
            _validate_against_schema(
                value, sub, root, f"{path}<allOf[{idx}]>", failures, issues,
                visited_refs=visited_refs, depth=depth + 1,
            )
    if "anyOf" in schema:
        ok_any = False
        for sub in schema["anyOf"]:
            tmp_f: list[ResponseFailureCategory] = []
            tmp_i: list[str] = []
            _validate_against_schema(
                value, sub, root, path, tmp_f, tmp_i, visited_refs=visited_refs, depth=depth + 1
            )
            if not tmp_f:
                ok_any = True
                break
        if not ok_any:
            failures.append("constraint_violation")
            issues.append(f"{path}: value did not match any branch in anyOf.")
    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            tmp_f = []
            tmp_i = []
            _validate_against_schema(
                value, sub, root, path, tmp_f, tmp_i, visited_refs=visited_refs, depth=depth + 1
            )
            if not tmp_f:
                matches += 1
        if matches != 1:
            failures.append("constraint_violation")
            issues.append(f"{path}: value matched {matches} branches of oneOf (expected 1).")
    if "not" in schema:
        tmp_f = []
        tmp_i = []
        _validate_against_schema(
            value, schema["not"], root, path, tmp_f, tmp_i, visited_refs=visited_refs, depth=depth + 1
        )
        if not tmp_f:
            failures.append("constraint_violation")
            issues.append(f"{path}: value matched forbidden 'not' schema.")


class StructuredJsonVerifier(BaseVerifier):
    """Separately validates RFC-8259 JSON syntax, recursive JSON Schema, required fields, and strict values."""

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

        # Validate caller-supplied JSON Schema first before accepting any output
        if ctx.expected_json_schema is not None:
            try:
                validate_json_schema_spec(ctx.expected_json_schema)
            except InvalidJsonSchemaError as exc:
                return VerificationResult(
                    status="ERROR",
                    method=self.name,
                    scope="structured_json_schema",
                    format_valid=None,
                    semantic_verified=False,
                    passed=False,
                    evidence=f"Malformed expected_json_schema: {exc}",
                    failure_categories=["constraint_violation"],
                    verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    uncertainty=1.0,
                    recovery_recommended=False,
                )

        raw, used_fence = _strip_code_fence(ctx.response_text)
        parsed: Any = None
        parse_ok = False
        wrapped_prose = False
        parse_err: Optional[str] = None

        try:
            parsed = strict_json_loads(raw)
            parse_ok = True
        except Exception as exc:
            parse_err = str(exc)
            m = re.search(r"(\{.*\}|\[.*\])", raw, re.DOTALL)
            if m:
                try:
                    parsed = strict_json_loads(m.group(1))
                    parse_ok = True
                    wrapped_prose = True
                except Exception as inner_exc:
                    parse_err = str(inner_exc)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if not parse_ok:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="structured_json_schema",
                format_valid=False,
                semantic_verified=False,
                passed=False,
                evidence=f"Response is not valid strict JSON ({parse_err}).",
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

        if ctx.expected_json_schema is not None:
            _validate_against_schema(
                parsed,
                ctx.expected_json_schema,
                ctx.expected_json_schema,
                "$",
                failures,
                issues,
            )

        if ctx.constraints.get("expected_values"):
            if not isinstance(parsed, dict):
                failures.append("missing_required_fields")
                issues.append("Expected JSON object when verifying expected_values.")
            else:
                for k, exp_v in dict(ctx.constraints["expected_values"]).items():
                    if k not in parsed:
                        failures.append("missing_required_fields")
                        issues.append(f"Missing key '{k}' required by expected_values.")
                    elif not strict_value_equals(parsed[k], exp_v):
                        failures.append("constraint_violation")
                        issues.append(
                            f"Field '{k}' value {parsed[k]!r} ({type(parsed[k]).__name__}) != expected {exp_v!r} ({type(exp_v).__name__})."
                        )

        if failures:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="structured_json_schema",
                format_valid=("invalid_json" not in failures and "formatting_violation" not in failures and "missing_required_fields" not in failures and "constraint_violation" not in failures),
                semantic_verified=False,
                passed=False,
                evidence=" | ".join(issues),
                failure_categories=list(dict.fromkeys(failures)),
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.05,
                recovery_recommended=True,
                details={"parsed_keys": list(parsed.keys()) if isinstance(parsed, dict) else None},
            )

        if req_keys or ctx.expected_json_schema:
            return VerificationResult(
                status="UNCERTAIN",
                method=self.name,
                scope="format_only_not_factual",
                format_valid=True,
                semantic_verified=False,
                passed=None,
                evidence=(
                    f"Strict JSON syntax and schema constraints verified "
                    "(factual values inside fields are not independently verified)."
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
            evidence="Valid strict JSON syntax verified; semantic content not independently verified.",
            failure_categories=["unverified_factual_statement"],
            verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
            uncertainty=0.5,
            recovery_recommended=False,
        )
