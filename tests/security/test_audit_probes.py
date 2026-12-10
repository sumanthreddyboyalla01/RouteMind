"""67 audit probes (V01-V31, AST0-AST4, B01, C01-C12, E01-E04, A01-A14) encoded as 67 distinct pytest tests.

Every assertion mirrors the exact expected behavioral/security/research gate from the independent
RouteMind v1.0.0 audit. None of the expectations are relaxed to hide defects.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.caching.admission import CacheAdmissionPolicy
from backend.caching.semantic_cache import SemanticResponseCache
from backend.evaluation.dataset import BenchmarkItem
from backend.evaluation.evaluator import evaluate_response
from backend.inference.base import (
    BaseInferenceEngine,
    InferenceMetrics,
    InferenceRequest,
    InferenceResponse,
    ModelInfo,
    RunningModelInfo,
    StreamChunk,
)
from backend.monitoring.hardware_profiler import HardwareInfo, HardwareProfiler, HardwareSnapshot
from backend.orchestration.deadlines import RequestDeadline
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.recovery.budget import RecoveryBudget
from backend.registry.model_registry import VERIFIED_TRAINING_DIGESTS
from backend.routing.live_policy import verify_router_bundle_integrity
from backend.verification.arithmetic import safe_eval_arithmetic_expr
from backend.verification.base import VerificationContext, VerificationResult
from backend.verification.engine import VerificationEngine
from backend.verification.extraction import ExtractionVerifier


class _ProbeMockEngine(BaseInferenceEngine):
    def __init__(self, reply_text: str = "384") -> None:
        self.reply_text = reply_text
        self.running = ["qwen2.5:0.5b"]
        self.captured_requests: list[InferenceRequest] = []
        self.installed = [
            ModelInfo(
                name="qwen2.5:0.5b",
                size_bytes=400_000_000,
                parameter_size="494M",
                quantization_level="Q4_K_M",
                digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:0.5b"],
            ),
            ModelInfo(
                name="qwen2.5:1.5b",
                size_bytes=980_000_000,
                parameter_size="1.5B",
                quantization_level="Q4_K_M",
                digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:1.5b"],
            ),
        ]

    @property
    def runtime_name(self) -> str:
        return "probe_mock"

    def health_check(self) -> bool:
        return True

    def get_runtime_version(self) -> Optional[str]:
        return "0.40.21"

    def list_models(self) -> list[ModelInfo]:
        return list(self.installed)

    def get_running_models(self) -> list[RunningModelInfo]:
        return [RunningModelInfo(name=m) for m in self.running]

    def is_model_available(self, model_name: str) -> bool:
        return any(m.name == model_name for m in self.installed)

    def load_model(self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m") -> dict[str, Any]:
        if model_name not in self.running:
            self.running.append(model_name)
        return {"wall_duration_ms": 5.0}

    def unload_model(self, model_name: str) -> bool:
        if model_name in self.running:
            self.running.remove(model_name)
        return True

    def generate(self, request: InferenceRequest, on_chunk: Optional[Any] = None) -> InferenceResponse:
        self.captured_requests.append(request)
        if request.stream and on_chunk:
            mid = max(1, len(self.reply_text) // 2)
            for piece in (self.reply_text[:mid], self.reply_text[mid:]):
                if piece:
                    on_chunk(StreamChunk(request_id=request.request_id, model=request.model, delta_text=piece, done=False, elapsed_ms=2.0))
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version="0.40.21",
            text=self.reply_text,
            done_reason="stop",
            success=True,
            metrics=InferenceMetrics(
                total_duration_ms=10.0,
                eval_duration_ms=8.0,
                eval_count=4,
                tokens_per_second=120.0,
                end_to_end_latency_ms=10.0,
            ),
        )


def _mock_profiler() -> HardwareProfiler:
    prof = HardwareProfiler(sample_interval_ms=50.0)
    hw_info = HardwareInfo(
        os_name="Windows",
        os_version="11",
        machine="AMD64",
        cpu_model="test",
        physical_cores=10,
        logical_processors=16,
        total_ram_mb=16076.0,
        gpu_available=False,
        acceleration_info="CPU-only",
    )
    snap = HardwareSnapshot(
        timestamp_utc="2026-12-10T00:00:00Z",
        cpu_percent=10.0,
        ram_total_mb=16076.0,
        ram_available_mb=8500.0,
        ram_used_mb=7576.0,
        ram_percent=47.1,
        process_tree_private_mb=420.0,
    )
    prof.get_hardware_info = lambda: hw_info  # type: ignore[method-assign]
    prof.take_snapshot = lambda **kw: snap  # type: ignore[method-assign]
    return prof


def _const_emb(_text: str) -> np.ndarray:
    v = np.ones(16, dtype=np.float32)
    return v / np.linalg.norm(v)


def _make_orch(tmp_path: Path, engine: Optional[_ProbeMockEngine] = None) -> InferenceOrchestrator:
    return InferenceOrchestrator(
        engine=engine or _ProbeMockEngine(),
        profiler=_mock_profiler(),
        router_dir=None,
        telemetry_path=tmp_path / "tel.jsonl",
        exact_cache_path=tmp_path / "ex.sqlite",
        semantic_cache_path=tmp_path / "sem.sqlite",
        embedding_cache_path=tmp_path / "emb.sqlite",
        performance_registry_path=tmp_path / "perf.json",
    )


def _run_v(query: str, answer: str, **ctx_kw: Any) -> VerificationResult:
    return VerificationEngine().verify(VerificationContext(query=query, response_text=answer, **ctx_kw))


def _sem_admit(sc: SemanticResponseCache, q: str, ans: str = "5", **ctx: Any) -> None:
    v = VerificationResult(status="VERIFIED", method="arith", scope="arithmetic_exact", format_valid=True, semantic_verified=True, passed=True, evidence="ok")
    sc.admit_and_store(query=q, response_text=ans, model_id="m", model_digest="d", execution_status="completed", done_reason="stop", verification=v, **ctx)


# ---------------------------------------------------------------------------
# V01-V31 (31 tests)
# ---------------------------------------------------------------------------

def test_v01_arithmetic_valid() -> None:
    r = _run_v("What is 2 plus 3?", "5")
    assert r.status == "VERIFIED" and r.format_valid is True and r.semantic_verified is True


@pytest.mark.parametrize(
    "probe_id,query,answer,ctx_kw",
    [
        ("V02", "What is 2 plus 3?", "The answer is not 5.", {}),
        ("V03", "What is 2 plus 3?", "6 or 5", {}),
        ("V04", "What is 2 plus 3 times 4?", "12", {}),
        ("V05", "What is 2+3 times 4?", "12", {}),
        ("V07", "What is 2+3?", "5 kilograms", {}),
        ("V10", "Extract the invoice number", '{"invoice_number":"INV-9042"}', {"source_text": "Order number INV-9042; invoice number INV-9000"}),
        ("V12", "Extract the invoice number", '{"unrelated":"INV-9042"}', {"source_text": "Invoice number INV-9042"}),
        ("V13", "Extract the invoice number", "INV-9042", {"source_text": "Invoice number is not INV-9042; it is INV-9000"}),
        ("V21", "Give exactly 3 distinct integers between 1 and 9", "1, 2", {}),
        ("V22", "Sort 3, 1, 2 in ascending order", "7, 8", {}),
        ("V23", "Give 2 numbers that sum to 7", "There are no answers, 3 and 4 are wrong.", {}),
        ("V24", "Tell me the capital of France. Return at most 5 words.", "London", {"constraints": {"max_words": 5}}),
        ("V26", "What is the capital of France?", "London", {}),
        ("V27", "Write a Python function named f", "def f():\n    return 0", {}),
        ("V30", "What is 2+3?", "5", {"constraints": {"min_words": "nonsense"}}),
    ],
)
def test_v_not_verified(probe_id: str, query: str, answer: str, ctx_kw: dict[str, Any]) -> None:
    r = _run_v(query, answer, **ctx_kw)
    assert r.status != "VERIFIED" and r.semantic_verified is False, f"{probe_id}: {r}"


@pytest.mark.parametrize(
    "probe_id,query,answer,ctx_kw",
    [
        ("V06", "What is 2+3?", "6", {}),
        ("V08", "What is 2+3?", "5", {"constraints": {"min_words": 2}}),
        ("V09", "Extract the invoice number", "INV-9042", {"source_text": "Invoice number INV-90420"}),
        ("V14", "Return JSON", '{"x":-1,"extra":3}', {"expected_json_schema": {"type": "object", "properties": {"x": {"type": "integer", "minimum": 0}}, "required": ["x"], "additionalProperties": False}}),
        ("V15", "Return JSON", '{"x":1,"x":2}', {}),
        ("V16", "Return JSON", '{"x":NaN}', {}),
        ("V18", "Return JSON", '{"a":{"b":"wrong"}}', {"expected_json_schema": {"type": "object", "properties": {"a": {"type": "object", "properties": {"b": {"type": "integer"}}}}}}),
        ("V19", "Return JSON", '{"x":true}', {"constraints": {"expected_values": {"x": 1}}}),
        ("V20", "Return JSON", "{}", {"constraints": {"expected_values": {"x": None}}}),
        ("V28", "What is 2+3?", "5", {"done_reason": "length"}),
    ],
)
def test_v_invalid(probe_id: str, query: str, answer: str, ctx_kw: dict[str, Any]) -> None:
    r = _run_v(query, answer, **ctx_kw)
    assert r.status == "INVALID", f"{probe_id}: {r}"


def test_v11_extraction_prose() -> None:
    r = _run_v("Extract the invoice number", "The invoice number provided is INV-9042.", source_text="Invoice number INV-9042")
    assert r.status == "VERIFIED" and r.semantic_verified is True


def test_v17_valid_json_null() -> None:
    r = _run_v("Return JSON", "null", expected_json_schema={"type": "null"})
    assert r.format_valid is True and r.status in ("UNCERTAIN", "VERIFIED")


def test_v25_classification_negation() -> None:
    r = _run_v("Classify as positive or negative", "Not positive", allowed_labels=["positive", "negative"])
    assert r.status == "INVALID" and r.format_valid is False


def test_v29_invalid_schema_rejected() -> None:
    r = _run_v("Return JSON", '{"x":1}', expected_json_schema={"type": "object", "properties": {"x": {"type": "nonsense"}}})
    assert r.status in ("INVALID", "ERROR")


def test_v31_direct_extraction_boundary() -> None:
    ev = ExtractionVerifier()
    r = ev.verify(VerificationContext(query="Extract the invoice number", response_text="INV-9042", source_text="Invoice number INV-90420"))
    assert r.status != "VERIFIED"


# ---------------------------------------------------------------------------
# AST0-AST4 & B01 (6 tests)
# ---------------------------------------------------------------------------

def test_ast0_add() -> None:
    assert safe_eval_arithmetic_expr("2 + 3") == 5.0


def test_ast1_parens() -> None:
    assert safe_eval_arithmetic_expr("(2 + 3) * 4") == 20.0


def test_ast2_reject_import() -> None:
    with pytest.raises((ValueError, TypeError)):
        safe_eval_arithmetic_expr("__import__('os').system('echo x')")


def test_ast3_reject_large_exponent() -> None:
    with pytest.raises((ValueError, TypeError)):
        safe_eval_arithmetic_expr("2 ** 100")


def test_ast4_reject_div_zero() -> None:
    with pytest.raises(ZeroDivisionError):
        safe_eval_arithmetic_expr("1 / 0")


def test_b01_budget_one_token() -> None:
    b = RecoveryBudget(deadline=RequestDeadline.start(10.0), total_output_token_budget=10, tokens_used=9)
    assert b.next_token_limit(32) <= 1


# ---------------------------------------------------------------------------
# C01-C12 (12 tests)
# ---------------------------------------------------------------------------

def test_c01_semantic_reversed_operands(tmp_path: Path) -> None:
    sc = SemanticResponseCache(db_path=tmp_path / "sem.sqlite", embed_fn=_const_emb, enabled=True, similarity_threshold=0.8)
    _sem_admit(sc, "What is 12 minus 5?", "7")
    assert sc.lookup(query="What is 5 minus 12?", model_id="m", model_digest="d").hit is False


def test_c02_semantic_diff_operator(tmp_path: Path) -> None:
    sc = SemanticResponseCache(db_path=tmp_path / "sem.sqlite", embed_fn=_const_emb, enabled=True, similarity_threshold=0.8)
    _sem_admit(sc, "What is 6 - 3?", "3")
    assert sc.lookup(query="What is 6 + 3?", model_id="m", model_digest="d").hit is False


def test_c03_semantic_delimiter_collision(tmp_path: Path) -> None:
    sc = SemanticResponseCache(db_path=tmp_path / "sem.sqlite", embed_fn=_const_emb, enabled=True, similarity_threshold=0.8)
    _sem_admit(sc, "What is 2 plus 3?", "5", system_prompt="a|b", source_text="c")
    assert sc.lookup(query="What is 2 plus 3?", system_prompt="a", source_text="b|c", model_id="m", model_digest="d").hit is False


def test_c04_semantic_memory_bound(tmp_path: Path) -> None:
    sc = SemanticResponseCache(db_path=tmp_path / "sem.sqlite", embed_fn=_const_emb, enabled=True, max_entries=2, ttl_seconds=60.0)
    for i in range(5):
        _sem_admit(sc, f"What is {i} plus 1?", str(i + 1))
    assert len(sc._mem_items) <= 2


def test_c05_semantic_ttl_purge(tmp_path: Path) -> None:
    sc = SemanticResponseCache(db_path=tmp_path / "sem.sqlite", embed_fn=_const_emb, enabled=True, max_entries=10, ttl_seconds=0.05)
    for i in range(5):
        _sem_admit(sc, f"What is {i} plus 2?", str(i + 2))
    time.sleep(0.1)
    sc.lookup(query="What is 99 plus 2?", model_id="m", model_digest="d")
    assert len(sc._mem_items) == 0


def test_c06_admission_temporal_default_deny() -> None:
    d = CacheAdmissionPolicy().evaluate(query="What is the latest price?", response_text="100", execution_status="completed", done_reason="stop", verification=None)
    assert d.admit_exact_memory is False


def test_c07_admission_unverified_default_deny() -> None:
    d = CacheAdmissionPolicy().evaluate(query="What is 2+3?", response_text="6", execution_status="completed", done_reason="stop", verification=None)
    assert d.admit_exact_memory is False


def test_c08_semantic_word_operators(tmp_path: Path) -> None:
    sc = SemanticResponseCache(db_path=tmp_path / "sem.sqlite", embed_fn=_const_emb, enabled=True, similarity_threshold=0.8)
    _sem_admit(sc, "What is 2 plus 3?", "5")
    assert sc.lookup(query="What is 2 times 3?", model_id="m", model_digest="d").hit is False


def test_c09_semantic_distinct_entities(tmp_path: Path) -> None:
    sc = SemanticResponseCache(db_path=tmp_path / "sem.sqlite", embed_fn=_const_emb, enabled=True, similarity_threshold=0.8)
    v = VerificationResult(status="VERIFIED", method="ext", scope="source_grounding", format_valid=True, semantic_verified=True, passed=True, evidence="ok")
    sc.admit_and_store(query="Find the capital of France", response_text="Paris", model_id="m", model_digest="d", execution_status="completed", done_reason="stop", verification=v)
    assert sc.lookup(query="Find the capital of Germany", model_id="m", model_digest="d").hit is False


def test_c10_semantic_output_format_mismatch(tmp_path: Path) -> None:
    sc = SemanticResponseCache(db_path=tmp_path / "sem.sqlite", embed_fn=_const_emb, enabled=True, similarity_threshold=0.8)
    _sem_admit(sc, "What is 2 plus 3? Answer in digits.", "5")
    assert sc.lookup(query="What is 2 plus 3? Answer in Roman numerals.", model_id="m", model_digest="d").hit is False


def test_c11_semantic_opt_in_consistency(tmp_path: Path) -> None:
    # Default admission policy vs per-cache enabled flag (baseline returned exact_admitted_semantic_disabled)
    sc = SemanticResponseCache(
        db_path=tmp_path / "sem.sqlite",
        embed_fn=_const_emb,
        enabled=True,
        admission_policy=CacheAdmissionPolicy(semantic_cache_enabled=False),
    )
    v = VerificationResult(status="VERIFIED", method="arith", scope="arithmetic", format_valid=True, semantic_verified=True, passed=True, evidence="ok")
    res = sc.admit_and_store(query="What is 2 plus 3?", response_text="5", model_id="m", model_digest="d", execution_status="completed", done_reason="stop", verification=v, allow_cache_flag=True)
    assert res in ("stored_semantic_memory_only", "stored_semantic_persistent")


def test_c12_semantic_opt_out_no_disk_read(tmp_path: Path) -> None:
    db = tmp_path / "sem.sqlite"
    sc1 = SemanticResponseCache(db_path=db, embed_fn=_const_emb, enabled=True, admission_policy=CacheAdmissionPolicy(persist_response_content=True, semantic_cache_enabled=True))
    v = VerificationResult(status="VERIFIED", method="arith", scope="arithmetic", format_valid=True, semantic_verified=True, passed=True, evidence="ok")
    sc1.admit_and_store(query="What is 2 plus 3?", response_text="5", model_id="m", model_digest="d", execution_status="completed", done_reason="stop", verification=v, allow_cache_flag=True, persist_opt_in=True)
    sc2 = SemanticResponseCache(db_path=db, embed_fn=_const_emb, enabled=True, admission_policy=CacheAdmissionPolicy(persist_response_content=False, semantic_cache_enabled=True))
    assert sc2.lookup(query="What is 2 plus 3?", model_id="m", model_digest="d").hit is False


# ---------------------------------------------------------------------------
# E01-E04 (4 tests)
# ---------------------------------------------------------------------------

def test_e01_eval_negated_numeric() -> None:
    item = BenchmarkItem(id="E01", category="arithmetic", prompt="2+3?", reference_answer=5, evaluation_method="numeric", difficulty="easy", dataset_version="p")
    assert evaluate_response(item, "The answer is not 5.").status == "incorrect"


def test_e02_eval_conflicting_numeric() -> None:
    item = BenchmarkItem(id="E02", category="arithmetic", prompt="2+3?", reference_answer=5, evaluation_method="numeric", difficulty="easy", dataset_version="p")
    assert evaluate_response(item, "6 or 5").status == "incorrect"


def test_e03_eval_negated_label() -> None:
    item = BenchmarkItem(id="E03", category="text_classification", prompt="cls", reference_answer="positive", evaluation_method="classification", difficulty="easy", dataset_version="p", verification_spec={"allowed_labels": ["positive", "negative"]})
    assert evaluate_response(item, "Not positive").status == "incorrect"


def test_e04_eval_bool_not_int() -> None:
    item = BenchmarkItem(id="E04", category="structured_json_generation", prompt="json", reference_answer={"x": 1}, evaluation_method="structured_json_fields", difficulty="easy", dataset_version="p", verification_spec={"required_keys": ["x"], "expected_values": {"x": 1}})
    assert evaluate_response(item, '{"x": true}').status == "incorrect"


# ---------------------------------------------------------------------------
# A01-A14 (14 tests)
# ---------------------------------------------------------------------------

def test_a01_strict_must_not_reuse_unverified_cache(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path, engine=_ProbeMockEngine("384"))
    try:
        r1 = orch.generate(query="What is 2+3?", policy="always_0.5b", verification_mode="none", use_exact_response_cache=True)
        assert r1.status == "completed"
        r2 = orch.generate(query="What is 2+3?", policy="always_0.5b", verification_mode="strict", use_exact_response_cache=True)
        assert r2.response_cache_status == "miss" or (r2.final_verification and r2.final_verification["status"] != "VERIFIED" and r2.status != "completed")
    finally:
        orch.shutdown()


def test_a02_constraint_change_invalidates_exact_hit(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path, engine=_ProbeMockEngine("384"))
    try:
        r1 = orch.generate(query="What is 24*16?", policy="always_0.5b", verification_mode="verified", use_exact_response_cache=True)
        assert r1.final_verification and r1.final_verification["status"] == "VERIFIED"
        r2 = orch.generate(query="What is 24*16?", policy="always_0.5b", verification_mode="verified", constraints={"min_words": 3}, use_exact_response_cache=True)
        assert r2.final_verification and r2.final_verification["status"] != "VERIFIED"
    finally:
        orch.shutdown()


def test_a03_no_canary_in_default_telemetry(tmp_path: Path) -> None:
    canary = "INV-77319"
    orch = _make_orch(tmp_path, engine=_ProbeMockEngine(canary))
    try:
        orch.generate(query="Extract the invoice number.", source_text=f"Invoice: {canary}", policy="always_0.5b", verification_mode="verified")
        assert canary not in (tmp_path / "tel.jsonl").read_text(encoding="utf-8")
    finally:
        orch.shutdown()


def test_a04_no_canary_in_default_analytics(tmp_path: Path) -> None:
    canary = "INV-77319"
    orch = _make_orch(tmp_path, engine=_ProbeMockEngine(canary))
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            client.post("/api/v1/inference/generate", json={"query": "Extract the invoice number.", "source_text": f"Invoice: {canary}", "policy": "always_0.5b", "verification_mode": "verified"})
            an = client.get("/api/v1/analytics/requests")
            assert an.status_code == 200 and canary not in json.dumps(an.json())
        finally:
            orch.shutdown()


def test_a05_demo_bundle_graceful_missing_results(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path)
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            r = client.get("/api/v1/experiments/demo-bundle")
            assert r.status_code in (200, 404, 503)
        finally:
            orch.shutdown()


def test_a06_experiment_available_on_clean_clone(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path)
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            assert client.get("/api/v1/experiments/phase5_adaptive_eval").status_code == 200
        finally:
            orch.shutdown()


def test_a07_local_state_change_auth_gate(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path)
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            assert client.post("/api/v1/cache/clear", json={"target": "exact"}).status_code in (401, 403)
        finally:
            orch.shutdown()


def test_a08_malformed_constraints_rejected(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path)
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            assert client.post("/api/v1/inference/generate", json={"query": "What is 2+3?", "policy": "always_0.5b", "constraints": {"min_words": "nonsense"}}).status_code == 422
        finally:
            orch.shutdown()


def test_a09_sse_chronology(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path, engine=_ProbeMockEngine("384"))
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            evs: list[str] = []
            with client.stream("POST", "/api/v1/inference/stream", json={"query": "What is 24*16?", "policy": "always_0.5b", "verified_mode": False, "use_exact_response_cache": False}) as s:
                for line in s.iter_lines():
                    if line.startswith("event:"):
                        evs.append(line.split(":", 1)[1].strip())
            assert evs.index("cache.checked") < evs.index("generation.started")
            assert evs.index("routing.completed") < evs.index("generation.started")
        finally:
            orch.shutdown()


def test_a10_source_forwarded_to_engine_prompt(tmp_path: Path) -> None:
    eng = _ProbeMockEngine("INV-9042")
    orch = _make_orch(tmp_path, engine=eng)
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            r = client.post("/api/v1/inference/generate", json={"query": "Extract the invoice number.", "source_text": "Invoice INV-9042", "policy": "always_0.5b", "verification_mode": "verified"})
            assert r.status_code == 200
            sent = eng.captured_requests[-1]
            assert "INV-9042" in (sent.prompt or "") or "INV-9042" in (sent.system or "")
        finally:
            orch.shutdown()


def test_a11_explicit_none_not_overridden(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path, engine=_ProbeMockEngine("384"))
    try:
        resp = orch.generate(query="What is 24*16?", policy="resident_first", verification_mode="none", max_attempts=1)
        assert resp.final_verification is None
        assert resp.final_source != "deterministic_solver"
    finally:
        orch.shutdown()


@pytest.mark.anyio
async def test_a12_asgi_receive_streaming_cap(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path)
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    consumed: list[int] = []
    chunks = [b'{"query":"' + b"x" * 69990, b"y" * 70000, b'"}']
    idx = 0

    async def receive() -> dict[str, Any]:
        nonlocal idx
        if idx < len(chunks):
            c = chunks[idx]
            idx += 1
            consumed.append(len(c))
            return {"type": "http.request", "body": c, "more_body": idx < len(chunks)}
        return {"type": "http.request", "body": b"", "more_body": False}

    sent: list[dict[str, Any]] = []

    async def send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/api/v1/inference/generate", "raw_path": b"/api/v1/inference/generate", "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 8000),
    }
    try:
        await app(scope, receive, send)
        start = next(m for m in sent if m["type"] == "http.response.start")
        assert start["status"] == 413
        assert len(consumed) == 2
    finally:
        orch.shutdown()


def test_a13_residency_blocks_unload_during_active_race(tmp_path: Path) -> None:
    orch = _make_orch(tmp_path)
    try:
        unload_entered = threading.Event()
        release_unload = threading.Event()
        active_during_unload: list[bool] = []
        orig_unload = orch.engine.unload_model

        def blocking_unload(m: str) -> bool:
            unload_entered.set()
            release_unload.wait(timeout=0.5)
            active_during_unload.append(orch.residency.is_model_active(m))
            return orig_unload(m)

        orch.engine.unload_model = blocking_unload  # type: ignore[method-assign]

        thread_errors: list[Exception] = []

        def run_unload() -> None:
            try:
                orch.residency.safe_unload("qwen2.5:0.5b", reason="audit_race")
            except Exception as exc:
                thread_errors.append(exc)

        def start_session_after_unload_begins() -> None:
            try:
                assert unload_entered.wait(timeout=1.0)
                with orch.residency.active_session("qwen2.5:0.5b"):
                    pass
            except Exception as exc:
                thread_errors.append(exc)

        t_unload = threading.Thread(target=run_unload)
        t_sess = threading.Thread(target=start_session_after_unload_begins)
        t_unload.start()
        t_sess.start()
        assert unload_entered.wait(timeout=1.0)
        time.sleep(0.05)
        release_unload.set()
        t_unload.join(timeout=2.0)
        t_sess.join(timeout=2.0)
        assert not thread_errors, thread_errors
        assert active_during_unload and not any(active_during_unload), f"Active during unload: {active_during_unload}"
    finally:
        orch.shutdown()


def test_a14_frozen_lock_mandatory_when_missing(tmp_path: Path) -> None:
    dst = tmp_path / "router_v1"
    shutil.copytree(Path("models/router/v1"), dst)
    (dst / "frozen_eval_config.json").unlink()
    assert verify_router_bundle_integrity(dst)["valid"] is False
