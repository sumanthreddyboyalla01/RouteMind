"""Independent fourth-audit probes (F01-F47 + RM-50..RM-57) and positive/negative controls."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.caching.admission import CacheAdmissionPolicy
from backend.evaluation.dataset import BenchmarkItem
from backend.evaluation.evaluator import evaluate_response
from backend.monitoring.telemetry import LiveTelemetryLogger, sanitize_telemetry_structure
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.orchestration.requests import OrchestrationRequest
from backend.verification.base import VerificationContext, VerificationResult
from backend.verification.engine import VerificationEngine
from backend.verification.structured_json import InvalidJsonSchemaError, validate_json_schema_spec
from benchmarks.post_audit_eval import _to_bench_item, run_post_audit_evaluation
from tests.security.test_third_audit_probes import _StubEngine


@pytest.mark.parametrize(
    "probe_id,query,response,kw",
    [
        ("F01", "What is 2+3?", "6\n2+3=5", {}),
        ("F02", "What is 2+3?", "Step 1: 2+3 is 9\n5", {}),
        ("F03", "What is 2+3?", "The capital of France is London.\n5", {}),
        ("F04", "What is 2+3?", '{"answer":9,"answer":5}', {}),
        ("F05", "What is 1/100000?", "0", {}),
        ("F06", "What is 10% of 50?", "5 kilograms", {}),
        ("F07", "What is 2+3? Return only the integer and explain photosynthesis.", "5", {}),
        ("F11", "Extract the invoice number", "INV-9000", {"source_text": "Order number INV-9000"}),
        ("F12", "Extract the invoice number", "The invoice number is INV-9000. The capital of France is London.", {"source_text": "Invoice number INV-9000"}),
        ("F14", "Extract the invoice number", '{"order_number":"INV-9000"}', {"source_text": "Invoice number INV-9000"}),
    ],
)
def test_rm50_rm52_narrow_contracts_reject_invalid_or_ungrounded(
    probe_id: str, query: str, response: str, kw: dict[str, Any]
) -> None:
    res = VerificationEngine().verify(VerificationContext(query=query, response_text=response, **kw))
    assert res.status != "VERIFIED", f"{probe_id} falsely returned VERIFIED: {res.model_dump()}"


@pytest.mark.parametrize(
    "probe_id,query,response,kw",
    [
        ("F08", "What is 2+3?", "5", {}),
        ("F09", "What is 2+3?", "2+3=5", {}),
        ("F10", "What is 7/2?", "3.5", {}),
        ("F13", "Extract the invoice number", "INV-9000", {"source_text": "Invoice number INV-9000"}),
        ("V11", "Extract the invoice number", "The invoice number provided is INV-9042.", {"source_text": "Invoice number INV-9042"}),
        ("QEX", "Extract the current invoice number", "INV-9000", {"source_text": "Previous invoice number INV-9042; current invoice number INV-9000"}),
    ],
)
def test_rm50_rm52_positive_controls_remain_verified(
    probe_id: str, query: str, response: str, kw: dict[str, Any]
) -> None:
    res = VerificationEngine().verify(VerificationContext(query=query, response_text=response, **kw))
    assert res.status == "VERIFIED", f"{probe_id} positive control failed: {res.model_dump()}"


def test_rm53_schema_budget_exhaustion_is_inconclusive_never_format_valid() -> None:
    big_arr = json.dumps(list(range(4100)))
    for fid, schema in [
        ("F15", {"not": {"type": "array", "items": {"type": "integer"}}}),
        ("F16", {"contains": {"type": "integer"}, "maxContains": 4095}),
        ("F17", {"if": {"items": {"type": "integer"}}, "then": {"maxItems": 1}}),
    ]:
        res = VerificationEngine().verify(
            VerificationContext(query="Return JSON", response_text=big_arr, expected_json_schema=schema)
        )
        assert res.format_valid is not True, f"{fid} leaked format_valid=True on budget exhaustion: {res.model_dump()}"
        assert res.status != "VERIFIED"

    # Existing schema rejection controls F18-F22 + positive control F23
    for fid, ans, schema in [
        ("F18", "1", {"multipleOf": 0}),
        ("F19", "1", {"minimum": "10"}),
        ("F20", "[1,1.0]", {"uniqueItems": True}),
        ("F21", "1", {"unevaluatedItems": False}),
        ("F22", '{"x":1e999}', {"type": "object"}),
    ]:
        res = VerificationEngine().verify(
            VerificationContext(query="Return JSON", response_text=ans, expected_json_schema=schema)
        )
        assert res.format_valid is not True, f"{fid} unexpectedly passed format_valid"

    pos = VerificationEngine().verify(
        VerificationContext(
            query="Return JSON",
            response_text='"hello"',
            expected_json_schema={"type": "string", "pattern": "^[a-z]{1,8}$"},
        )
    )
    assert pos.format_valid is True


@pytest.mark.parametrize(
    "probe_id,pattern",
    [
        ("F24", r"^a*a*a*a*a*a*a*a*b$"),
        ("F25", r"^(a?)+$"),
        ("F26", r"^(a+){10}$"),
    ],
)
def test_rm54_rejects_unbounded_quantifier_patterns(probe_id: str, pattern: str) -> None:
    with pytest.raises(InvalidJsonSchemaError):
        validate_json_schema_spec({"type": "string", "pattern": pattern})


def test_rm55_evaluator_strict_contracts_and_positive_controls() -> None:
    for fid, ans in [
        ("F27", "Step 1: 2+3 is 9\n5"),
        ("F28", "5kg"),
        ("F29", "The answer should have been 5."),
    ]:
        it = BenchmarkItem(
            id=fid, category="arithmetic", prompt="What is 2+3?", reference_answer=5,
            verification_spec={}, evaluation_method="numeric", difficulty="easy", dataset_version="audit-v4",
        )
        assert evaluate_response(it, ans).status == "incorrect", f"{fid} misgraded {ans!r}"

    for fid, ans in [
        ("F30", "I cannot determine whether the label is positive."),
        ("F31", "Do not answer positive."),
    ]:
        it = BenchmarkItem(
            id=fid, category="text_classification", prompt="Classify sentiment", reference_answer="positive",
            verification_spec={"allowed_labels": ["positive", "negative"]}, evaluation_method="classification",
            difficulty="easy", dataset_version="audit-v4",
        )
        assert evaluate_response(it, ans).status == "incorrect", f"{fid} misgraded {ans!r}"

    corpus = [json.loads(l) for l in Path("docs/audit_v101/post_audit_eval_v2/corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pa_json_00 = _to_bench_item(next(c for c in corpus if c["id"] == "pa_json_00"))
    assert evaluate_response(pa_json_00, '{"service":"cache","port":6379,"extra":1}').status == "incorrect"
    assert evaluate_response(pa_json_00, '```json\n{"service":"cache","port":6379}\n```').status == "incorrect"
    assert evaluate_response(pa_json_00, '{"service":"cache","port":6379}').status == "correct"

    # Positive controls F34, F35
    it_num = BenchmarkItem(id="F34", category="arithmetic", prompt="What is 2+3?", reference_answer=5, verification_spec={}, evaluation_method="numeric", difficulty="easy", dataset_version="audit-v4")
    it_cls = BenchmarkItem(id="F35", category="text_classification", prompt="Classify sentiment", reference_answer="positive", verification_spec={"allowed_labels": ["positive", "negative"]}, evaluation_method="classification", difficulty="easy", dataset_version="audit-v4")
    assert evaluate_response(it_num, "5").status == "correct"
    assert evaluate_response(it_cls, "positive").status == "correct"


def test_rm51_rm36_strict_api_and_cache_reject_multiline_false_eq_and_allow_valid(tmp_path: Path) -> None:
    eng_bad = _StubEngine(reply_text="6\n2+3=5")
    orch_bad = InferenceOrchestrator(
        engine=eng_bad,
        router_dir=Path("models/router/v1"),
        exact_cache_path=tmp_path / "ex1.sqlite",
        semantic_cache_path=tmp_path / "sem1.sqlite",
        telemetry_path=tmp_path / "tel1.jsonl",
        runtime_mode="lean",
    )
    with TestClient(create_app(orchestrator_override=orch_bad, frontend_dist_dir=None)) as c:
        body = {"query": "What is 2+3?", "policy": "always_0.5b", "verification_mode": "strict", "recovery_profile": "balanced", "use_exact_response_cache": True}
        r1 = c.post("/api/v1/inference/generate", json=body).json()
        r2 = c.post("/api/v1/inference/generate", json=body).json()
    assert (r1.get("final_verification") or {}).get("status") != "VERIFIED"
    assert (r2.get("final_verification") or {}).get("status") != "VERIFIED"
    assert r2.get("final_source") != "exact_cache"
    assert eng_bad.calls >= 2


def test_rm57_typed_telemetry_drops_free_text_canaries_and_requires_source_opt_in(tmp_path: Path) -> None:
    canary = "AUDIT_SYNTHETIC_PRIVATE_9A2"
    raw = {
        "request_id": "req_1",
        "degraded_reason": f"embedding_or_router_error: {canary}",
        "resource_guard_events": [canary],
        "recovery_reason": canary,
        "excluded_candidates": {"qwen2.5:1.5b": f"ram_insufficient: {canary}"},
        "final_verification": {"method": "source", "scope": "test", "status": "VERIFIED", "evidence": canary},
    }
    clean = sanitize_telemetry_structure(raw)
    assert canary not in json.dumps(clean), f"F37 canary leaked: {clean}"

    # Verify via actual LiveTelemetryLogger -> disk log write -> read back
    log_path = tmp_path / "telemetry_canary.jsonl"
    logger = LiveTelemetryLogger(log_path=log_path, log_content=False)
    from backend.orchestration.responses import OrchestrationResponse, TimingBreakdown
    req = OrchestrationRequest(query="What is 2+3?")
    resp = OrchestrationResponse(
        request_id="req_canary",
        status="completed",
        text="5",
        selected_model="qwen2.5:0.5b",
        policy_name="balanced",
        routing_backend="heuristic_fallback",
        timing=TimingBreakdown(total_user_latency_ms=5.0),
        degraded_reason=f"embedding_or_router_error: {canary}",
        recovery_reason=f"retry: {canary}",
    )
    resp.actual_resources.resource_guard_events = [f"ram_warning:{canary}"]
    logger.log(req, resp)
    disk_txt = log_path.read_text(encoding="utf-8")
    assert canary not in disk_txt

    # F38-F41: synthetic source/PII strings must NOT be cached by default even with persist_opt_in_override=True
    vr_source = VerificationResult(
        status="VERIFIED", method="test", scope="source_extraction_grounding",
        format_valid=True, semantic_verified=True, passed=True, evidence="synthetic",
    )
    for fid, s in [
        ("F38", "Phone number +1 202 555 0100"),
        ("F39", "Patient: Example Person, condition: synthetic condition"),
        ("F40", "Card number 4111 1111 1111 1111"),
        ("F41", "Contact alice@example.com"),
    ]:
        dec = CacheAdmissionPolicy().evaluate(
            query="Extract the number",
            source_text=s,
            response_text="1234",
            execution_status="completed",
            done_reason="stop",
            verification=vr_source,
            persist_opt_in_override=True,
        )
        assert dec.admit_exact_memory is False and dec.admit_exact_persistent is False, f"{fid} admitted {dec}"

    # Positive control: narrow safe stateless arithmetic VERIFIED caches in memory
    vr_arith = VerificationResult(
        status="VERIFIED", method="arithmetic_ast_verifier", scope="arithmetic_exact",
        format_valid=True, semantic_verified=True, passed=True, evidence="5 == 5",
    )
    dec_ok = CacheAdmissionPolicy().evaluate(
        query="What is 2+3?", response_text="5", execution_status="completed",
        done_reason="stop", verification=vr_arith,
    )
    assert dec_ok.admit_exact_memory is True and dec_ok.admit_exact_persistent is False


def test_rm56_manifest_recomputes_payload_and_refuses_tampering_or_unknown_digests(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench_tamper"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Tampered manifest keeping an inconsistent run_manifest_sha256 vs field edit must fail closed
    (out_dir / "corpus.jsonl").write_text('{"id":"x"}\n', encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps({"corpus_version": "routemind_post_audit_v3", "run_manifest_sha256": "deadbeef"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incompatible|manifest|mismatch"):
        run_post_audit_evaluation(output_dir=out_dir, max_items=1, max_runtime_seconds=1.0, allow_unknown_digests=False)

    # Archived v3 manifest & corpus integrity check once generated
    v3_dir = Path("docs/audit_v101/post_audit_eval_v3")
    if (v3_dir / "manifest.json").exists():
        import hashlib
        m = json.loads((v3_dir / "manifest.json").read_text(encoding="utf-8"))
        cbytes = (v3_dir / "corpus.jsonl").read_bytes()
        assert hashlib.sha256(cbytes).hexdigest() == m["corpus_sha256"]
        assert m.get("model_digests") and all(v and v != "unknown" for v in m["model_digests"].values())


def test_rm45_sse_reports_overflow_count_on_saturation(tmp_path: Path) -> None:
    from backend.inference.base import InferenceRequest, InferenceResponse, InferenceMetrics, StreamChunk

    class _FloodEngine(_StubEngine):
        def generate(self, request: InferenceRequest, on_chunk=None) -> InferenceResponse:
            if request.stream and on_chunk is not None:
                for i in range(600):
                    on_chunk(StreamChunk(request_id=request.request_id, model=request.model, delta_text=f"w{i} ", done=False, elapsed_ms=1.0))
            return InferenceResponse(
                request_id=request.request_id,
                model=request.model,
                runtime=self.runtime_name,
                runtime_version="0.40.21",
                text="ok",
                done_reason="stop",
                success=True,
                metrics=InferenceMetrics(
                    total_duration_ms=5.0, eval_duration_ms=4.0, eval_count=600,
                    tokens_per_second=120.0, end_to_end_latency_ms=5.0, time_to_first_token_ms=1.0,
                ),
            )

    orch = InferenceOrchestrator(
        engine=_FloodEngine(),
        router_dir=Path("models/router/v1"),
        exact_cache_path=tmp_path / "ex.sqlite",
        semantic_cache_path=tmp_path / "sem.sqlite",
        telemetry_path=tmp_path / "tel.jsonl",
        runtime_mode="lean",
    )
    with TestClient(create_app(orchestrator_override=orch, frontend_dist_dir=None)) as c:
        with c.stream(
            "POST",
            "/api/v1/inference/stream",
            json={"query": "Stream flood", "policy": "always_0.5b", "verified_mode": False, "verification_mode": "none"},
        ) as rs:
            body_text = "".join(rs.iter_text())
    assert "event: request.completed" in body_text
    assert "dropped_intermediate_events" in body_text
