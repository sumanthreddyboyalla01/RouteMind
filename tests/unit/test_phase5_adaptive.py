"""Comprehensive mocked/deterministic unit tests for Phase 5 verification, recovery, and caching."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from backend.caching.admission import CacheAdmissionPolicy
from backend.caching.exact_cache import ExactResponseCache
from backend.caching.semantic_cache import SemanticResponseCache
from backend.caching.validation import run_semantic_cache_adversarial_suite
from backend.features.extractor import default_candidate_catalog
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
from backend.recovery.budget import RecoveryBudget, RecoveryProfileConfig
from backend.recovery.corrective_prompts import build_corrective_prompt, corrective_action_signature
from backend.registry.model_registry import VERIFIED_TRAINING_DIGESTS
from backend.verification.arithmetic import safe_eval_arithmetic_expr
from backend.verification.base import VerificationContext
from backend.verification.engine import VerificationEngine
from backend.verification.taxonomy import classify_failure_origins
from benchmarks.verification_workloads import build_phase5_corpus


class _MockAdaptiveEngine(BaseInferenceEngine):
    """Fake local inference engine simulating wrong-first / corrected-retry / escalation flows."""

    def __init__(self, script_fn: Any) -> None:
        self.script_fn = script_fn
        self.running: list[str] = ["qwen2.5:0.5b"]
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self.installed = [
            ModelInfo(name="qwen2.5:0.5b", size_bytes=400_000_000, digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:0.5b"]),
            ModelInfo(name="qwen2.5:1.5b", size_bytes=980_000_000, digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:1.5b"]),
        ]

    @property
    def runtime_name(self) -> str:
        return "mock_adaptive"

    def health_check(self) -> bool:
        return True

    def get_runtime_version(self) -> Optional[str]:
        return "0.40.21-mock"

    def list_models(self) -> list[ModelInfo]:
        return list(self.installed)

    def get_running_models(self) -> list[RunningModelInfo]:
        with self._lock:
            return [RunningModelInfo(name=m) for m in self.running]

    def is_model_available(self, model_name: str) -> bool:
        return any(m.name == model_name for m in self.installed)

    def cancel_active_request(self) -> bool:
        return True

    def load_model(self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m") -> dict[str, Any]:
        with self._lock:
            if model_name not in self.running:
                self.running.append(model_name)
        return {"wall_duration_ms": 15.0}

    def unload_model(self, model_name: str) -> bool:
        with self._lock:
            if model_name in self.running:
                self.running.remove(model_name)
        return True

    def generate(self, request: InferenceRequest, on_chunk: Optional[Any] = None) -> InferenceResponse:
        with self._lock:
            idx = len(self.calls)
            self.calls.append({"model": request.model, "prompt": request.prompt, "max_toks": request.generation.num_predict})
        text, ok, done_reason, tok = self.script_fn(idx, request)
        if request.stream and on_chunk and text:
            on_chunk(
                StreamChunk(
                    request_id=request.request_id,
                    model=request.model,
                    delta_text=text,
                    done=True,
                    elapsed_ms=10.0,
                )
            )
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version="0.40.21-mock",
            text=text,
            done_reason=done_reason,
            success=ok,
            metrics=InferenceMetrics(
                total_duration_ms=25.0,
                eval_duration_ms=20.0,
                eval_count=tok,
                tokens_per_second=50.0,
                end_to_end_latency_ms=28.0,
            ),
        )


def _fake_profiler(avail_mb: float = 7500.0) -> HardwareProfiler:
    prof = HardwareProfiler(sample_interval_ms=50.0)
    hw_info = HardwareInfo(
        os_name="Windows",
        os_version="11",
        machine="AMD64",
        cpu_model="i7-test",
        physical_cores=10,
        logical_processors=16,
        total_ram_mb=16076.0,
        gpu_available=False,
        acceleration_info="CPU-only mock",
    )
    snap = HardwareSnapshot(
        timestamp_utc="now",
        cpu_percent=12.0,
        ram_total_mb=16076.0,
        ram_available_mb=avail_mb,
        ram_used_mb=16076.0 - avail_mb,
        ram_percent=((16076.0 - avail_mb) / 16076.0) * 100.0,
        process_tree_private_mb=720.0,
    )
    prof.get_hardware_info = lambda: hw_info  # type: ignore[method-assign]
    prof.take_snapshot = lambda **kw: snap  # type: ignore[method-assign]
    return prof


def test_arithmetic_parser_safety_and_deterministic_verifiers() -> None:
    # Safe AST arithmetic succeeds on valid bounded expressions
    assert safe_eval_arithmetic_expr("(24 * 16) + 10") == pytest.approx(394.0)
    # Disallows arbitrary calls / imports / huge exponents
    with pytest.raises(ValueError):
        safe_eval_arithmetic_expr("__import__('os').system('echo x')")
    with pytest.raises(ValueError):
        safe_eval_arithmetic_expr("2 ** 100")

    ve = VerificationEngine()
    # Catches Phase 4 "480" bug for 24 * 16 cleanly!
    res_bad = ve.verify(VerificationContext(query="What is 24 multiplied by 16?", response_text="480"))
    assert res_bad.status == "INVALID"
    assert res_bad.deterministic_answer == 384
    assert "invalid_numerical_answer" in res_bad.failure_categories

    # Valid JSON vs factually unsupported JSON values MUST separate format_valid vs semantic_verified
    res_json = ve.verify(
        VerificationContext(
            query='Return JSON with keys "name" and "role".',
            response_text='{"name": "Ada", "role": "engineer"}',
        )
    )
    assert res_json.format_valid is True
    assert res_json.semantic_verified is False
    assert res_json.status == "UNCERTAIN"

    # Missing required field catches INVALID
    res_missing = ve.verify(
        VerificationContext(
            query='Return JSON with keys "name", "role", and "tier".',
            response_text='{"name": "Ada", "role": "engineer"}',
        )
    )
    assert res_missing.status == "INVALID"
    assert "missing_required_fields" in res_missing.failure_categories

    # Extraction source grounding catches hallucinated codes
    res_ext_bad = ve.verify(
        VerificationContext(
            query='Extract the invoice number from "Order INV-9042 approved".',
            response_text="INV-9999",
        )
    )
    assert res_ext_bad.status == "INVALID"
    assert "unsupported_extracted_info" in res_ext_bad.failure_categories

    # Constraint satisfaction & classification & static AST code syntax (never exec!)
    res_con = ve.verify(
        VerificationContext(
            query="Sort these numbers in ascending order: 9, 2, 5.",
            response_text="2, 5, 9",
        )
    )
    assert res_con.status == "VERIFIED"

    res_code = ve.verify(
        VerificationContext(
            query="Write a Python function named add_two(x) returning x + 2.",
            response_text="```python\ndef add_two(x):\n    return x + 2\n```",
        )
    )
    assert res_code.format_valid is True
    assert res_code.semantic_verified is False
    assert res_code.status == "UNCERTAIN"  # Static syntax NEVER marks functional execution verified!

    # Taxonomy separates operational vs response failures
    orig = classify_failure_origins(["timeout", "invalid_json", "resource_exhaustion"])
    assert orig["operational"] == ["timeout", "resource_exhaustion"]
    assert orig["response"] == ["invalid_json"]


def test_corrective_prompt_untrusted_isolation_and_dedup() -> None:
    ve = VerificationEngine()
    ver = ve.verify(VerificationContext(query="Return JSON with keys a, b.", response_text="not json"))
    p1, tpl = build_corrective_prompt("Return JSON with keys a, b.", ver, required_fields=["a", "b"])
    assert tpl == "corrective_invalid_json"
    assert "untrusted data" in p1.lower()
    s1 = corrective_action_signature("qwen2.5:0.5b", "retry_same_model", p1)
    s2 = corrective_action_signature("qwen2.5:0.5b", "retry_same_model", p1)
    assert s1 == s2


def test_recovery_budgets_same_model_retry_escalation_and_partial_stream_protection(tmp_path: Path) -> None:
    # 1. Invalid JSON on attempt 1 -> same-model retry fixes JSON within 1 switch-free step!
    def _json_retry_script(idx: int, req: InferenceRequest) -> tuple[str, bool, str, int]:
        if idx == 0:
            return "Here is invalid {json", True, "stop", 8
        return '{"department": "Finance", "tier": "gold"}', True, "stop", 14

    eng = _MockAdaptiveEngine(_json_retry_script)
    orch = InferenceOrchestrator(
        engine=eng,
        router_dir=None,
        exact_cache_path=tmp_path / "ex1.sqlite",
        semantic_cache_path=tmp_path / "sem1.sqlite",
        telemetry_path=tmp_path / "t1.jsonl",
        performance_registry_path=tmp_path / "p1.json",
        profiler=_fake_profiler(),
    )
    resp = orch.generate(
        query='Return JSON with keys "department", "tier".',
        policy="small_first_fallback",
        max_output_tokens=64,
        max_attempts=2,
        timeout_seconds=10.0,
    )
    assert resp.status == "completed"
    assert resp.attempt_count == 2
    assert resp.final_source == "llm_retry"
    assert resp.attempts[1]["action_type"] == "retry_same_model"
    assert resp.recovery_action == "return_unverified"
    assert resp.final_verification is not None and resp.final_verification["format_valid"] is True
    assert resp.total_generated_tokens_all_attempts == 22

    # 2. Interactive stream mode emits provisional chunk and NEVER silently overwrites emitted tokens
    eng_bad_stream = _MockAdaptiveEngine(lambda idx, r: ("480", True, "stop", 3))
    orch2 = InferenceOrchestrator(
        engine=eng_bad_stream,
        router_dir=None,
        exact_cache_path=tmp_path / "ex2.sqlite",
        semantic_cache_path=tmp_path / "sem2.sqlite",
        telemetry_path=tmp_path / "t2.jsonl",
        performance_registry_path=tmp_path / "p2.json",
        profiler=_fake_profiler(),
    )
    emitted: list[str] = []
    r_str = orch2.generate(
        query="What is 24 multiplied by 16?",
        policy="verified",
        stream=True,
        on_chunk=lambda c: emitted.append(c.delta_text),
    )
    assert "".join(emitted) == "480"
    assert r_str.text == "480"
    assert r_str.attempt_count == 1
    assert r_str.recovery_action == "return_unverified"
    assert r_str.final_verification is not None and r_str.final_verification["status"] == "INVALID"

    # 3. Budget exhaustion & shared token/attempt cap check
    dl = RequestDeadline.start(2.0)
    b = RecoveryBudget(deadline=dl, max_attempts=2, total_output_token_budget=20, attempts_used=2, tokens_used=20)
    ok, reason = b.can_attempt()
    assert ok is False and "max_attempts_exhausted" in str(reason)

    # 4. Under low RAM, memory_constrained profile keeps max_model_transitions=0 (never overrides ResourceGuard!)
    eng_ar = _MockAdaptiveEngine(lambda idx, r: ("999", True, "stop", 3))
    orch_low = InferenceOrchestrator(
        engine=eng_ar,
        router_dir=None,
        exact_cache_path=tmp_path / "ex3.sqlite",
        semantic_cache_path=tmp_path / "sem3.sqlite",
        telemetry_path=tmp_path / "t3.jsonl",
        performance_registry_path=tmp_path / "p3.json",
        profiler=_fake_profiler(avail_mb=2200.0),
    )
    r_mem = orch_low.generate(
        query="What is 24 multiplied by 16?",
        policy="small_first_fallback",
        recovery_profile="memory_constrained",
        max_attempts=2,
        timeout_seconds=10.0,
    )
    # Exhausted same-model retry -> explicit deterministic AST solver fallback rather than escalating into low RAM!
    assert r_mem.final_source == "deterministic_solver"
    assert r_mem.text == "384"
    assert r_mem.total_model_switches == 0

    orch.shutdown()
    orch2.shutdown()
    orch_low.shutdown()


def test_exact_response_cache_keys_privacy_ttl_eviction_and_concurrency(tmp_path: Path) -> None:
    # Sensitive queries MUST be blocked from cache admission!
    adm = CacheAdmissionPolicy(persist_response_content=False, semantic_cache_enabled=False)
    ec = ExactResponseCache(db_path=tmp_path / "exact.sqlite", ttl_seconds=60.0, max_entries=3, admission_policy=adm)

    k1, fp1 = ExactResponseCache.build_key(query="24*16", model_id="qwen2.5:0.5b", model_digest="d1", namespace="u1")
    k2, _ = ExactResponseCache.build_key(query="24*16", model_id="qwen2.5:0.5b", model_digest="d2", namespace="u1")
    k3, _ = ExactResponseCache.build_key(query="24*16", model_id="qwen2.5:0.5b", model_digest="d1", namespace="u2")
    assert len({k1, k2, k3}) == 3  # Digest & namespace isolation!

    # Failed / incomplete / truncated outputs rejected
    assert ec.admit_and_store(
        cache_key=k1, source_context_fingerprint=fp1, namespace="u1", query="What is 24*16?",
        response_text="384", model_id="qwen2.5:0.5b", model_digest="d1",
        execution_status="timeout", done_reason="stop", verification=None, generation_settings={},
    ).startswith("incomplete_or_failed")
    assert "sensitive" in ec.admit_and_store(
        cache_key=k1, source_context_fingerprint=fp1, namespace="u1", query="My password secret is 123",
        response_text="123", model_id="qwen2.5:0.5b", model_digest="d1",
        execution_status="completed", done_reason="stop", verification=None, generation_settings={},
    )

    # Privacy-by-default: persist_response_content=False keeps SQLite count=0 while serving memory LRU!
    from backend.verification.base import VerificationResult
    verified_v = VerificationResult(
        status="VERIFIED", method="arith", scope="arithmetic_exact",
        format_valid=True, semantic_verified=True, passed=True, evidence="ok",
    )
    status = ec.admit_and_store(
        cache_key=k1, source_context_fingerprint=fp1, namespace="u1", query="What is 24*16?",
        response_text="384", model_id="qwen2.5:0.5b", model_digest="d1",
        execution_status="completed", done_reason="stop", verification=verified_v, generation_settings={},
    )
    assert status == "stored_exact_memory_only"
    assert ec.stats()["sqlite_entries"] == 0
    assert ec.lookup(k1).hit is True

    # Opt-in persistence with TTL expiration & thread safety
    ec_p = ExactResponseCache(
        db_path=tmp_path / "exact_p.sqlite",
        ttl_seconds=1.0,
        max_entries=2,
        admission_policy=CacheAdmissionPolicy(persist_response_content=True),
    )

    def _worker(i: int) -> None:
        kk, fp = ExactResponseCache.build_key(query=f"q{i}", model_id="m", model_digest="d")
        ec_p.admit_and_store(
            cache_key=kk, source_context_fingerprint=fp, namespace="default", query=f"q{i}",
            response_text=f"ans{i}", model_id="m", model_digest="d",
            execution_status="completed", done_reason="stop", verification=verified_v, generation_settings={},
        )

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_worker, range(6)))
    assert ec_p.stats()["sqlite_entries"] <= 2  # Max-entries LRU bounded!
    # Expired lookup fails cleanly
    kk0, _ = ExactResponseCache.build_key(query="q5", model_id="m", model_digest="d")
    assert ec_p.lookup(kk0, now_ts=time.time() + 120.0).hit is False


def test_semantic_cache_adversarial_zero_false_hits_and_phase5_corpus_isolation() -> None:
    # Deterministic concept-cluster embedding yielding high cosine (>0.92) for BOTH valid paraphrases
    # AND near-neighbor numerical/entity/negation traps so equivalence guards carry the safety load!
    def _stress_embed(text: str) -> np.ndarray:
        t = text.lower()
        v = np.zeros(6, dtype=np.float32)
        if any(w in t for w in ("product", "multiplied", "sum", "plus", "tax", "convert")):
            v[0] = 1.0
        if any(w in t for w in ("extract", "invoice", "find", "vendor")):
            v[1] = 1.0
        if any(w in t for w in ("models", "supported", "catalog")):
            v[2] = 1.0
        if any(w in t for w in ("report", "summarize")):
            v[3] = 1.0
        if np.linalg.norm(v) == 0:
            v[4] = 1.0
        return v / np.linalg.norm(v)

    report = run_semantic_cache_adversarial_suite(_stress_embed, similarity_threshold=0.72)
    assert report["false_positive_reuse"] == 0
    assert report["false_reuse_rate"] == 0.0
    assert report["semantic_cache_precision"] == 1.0
    assert report["equivalent_hit_rate"] == 1.0

    # Verify Phase 5 corpus has zero leakage with Phases 1-4
    manifest = build_phase5_corpus(seed=5505)
    assert manifest["total_unique"] == 120
    assert manifest["overlap_with_phase1_to_4"] == 0
    assert manifest["dev_count"] >= 35
    assert manifest["eval_count"] >= 70


def test_extraction_verifier_task_a_audit_and_metric_denominators() -> None:
    from benchmarks.adaptive_reporting import aggregate_adaptive_policy_metrics

    ve = VerificationEngine()
    q_inv = 'Extract the invoice number from "Order INV-9042 approved".'

    # 1. Bare identifier -> VERIFIED (source support)
    r_bare = ve.verify(VerificationContext(query=q_inv, response_text="INV-9042"))
    assert r_bare.status == "VERIFIED" and r_bare.semantic_verified is True

    # 2. Wrapped conversational prose -> VERIFIED cleanly without false rejection!
    r_prose = ve.verify(VerificationContext(query=q_inv, response_text="The invoice number provided is INV-9042."))
    assert r_prose.status == "VERIFIED"

    # 3. Incorrect identifier -> INVALID
    r_bad = ve.verify(VerificationContext(query=q_inv, response_text="INV-9999"))
    assert r_bad.status == "INVALID" and "unsupported_extracted_info" in r_bad.failure_categories

    # 4. Multiple conflicting identifiers (one correct + one wrong) -> MUST REJECT!
    r_conflict = ve.verify(VerificationContext(query=q_inv, response_text="The invoice is INV-9042 or INV-9999."))
    assert r_conflict.status == "INVALID"

    # 5. Missing identifier -> INVALID
    r_miss = ve.verify(VerificationContext(query=q_inv, response_text="I see an approved order here."))
    assert r_miss.status == "INVALID"

    # 6. Negated identifier -> INVALID
    r_neg = ve.verify(VerificationContext(query=q_inv, response_text="The invoice number is not INV-9042."))
    assert r_neg.status == "INVALID"

    # 7. Unsupported entity type with verbose prose -> UNCERTAIN (not false accept or false reject!)
    r_unsup = ve.verify(
        VerificationContext(
            query='Extract the company motto from "Acme Builds Things reliably".',
            response_text="Based on the provided snippet, the motto appears to emphasize reliable building.",
        )
    )
    assert r_unsup.status == "UNCERTAIN" and r_unsup.semantic_verified is False

    # 8. Ambiguous extraction with no source -> UNSUPPORTED
    r_nosrc = ve.verify(VerificationContext(query="Extract the secret code please.", response_text="X-12", task_hint="information_extraction"))
    assert r_nosrc.status == "UNSUPPORTED"

    # Audit metrics: coverage, uncertain count, error detection precision & recall
    sample_recs = [
        {"item_id": "1", "status": "completed", "initial_eval_status": "correct", "final_eval_status": "correct", "initial_verification": {"status": "VERIFIED"}, "final_source": "llm_initial"},
        {"item_id": "2", "status": "completed", "initial_eval_status": "incorrect", "final_eval_status": "incorrect", "initial_verification": {"status": "INVALID"}, "final_source": "llm_initial"},
        {"item_id": "3", "status": "completed", "initial_eval_status": "incorrect", "final_eval_status": "incorrect", "initial_verification": {"status": "UNCERTAIN"}, "final_source": "llm_initial"},
        {"item_id": "4", "status": "completed", "initial_eval_status": "correct", "final_eval_status": "correct", "initial_verification": {"status": "INVALID"}, "final_source": "llm_initial"},
    ]
    agg = aggregate_adaptive_policy_metrics("audit_pol", sample_recs)
    assert agg["supported_verification_count"] == 3
    assert agg["uncertain_verification_count"] == 1
    assert agg["verification_coverage"] == pytest.approx(0.75)
    assert agg["error_detection_precision"] == pytest.approx(0.5)
    assert agg["error_detection_recall"] == pytest.approx(0.5)
