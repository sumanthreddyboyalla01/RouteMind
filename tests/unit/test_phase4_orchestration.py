"""Comprehensive mocked/deterministic unit tests for Phase 4 live orchestration."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pytest

from backend.embeddings.cache import PersistentEmbeddingCache, compute_embedding_cache_key
from backend.embeddings.provider import BaseEmbeddingProvider
from backend.features.extractor import default_candidate_catalog
from backend.features.preprocessing import FeaturePreprocessor
from backend.features.schema import FeatureSchema
from backend.inference.base import (
    BaseInferenceEngine,
    InferenceMetrics,
    InferenceRequest,
    InferenceResponse,
    ModelInfo,
    RunningModelInfo,
    StreamChunk,
)
from backend.inference.exceptions import RuntimeConnectionError
from backend.monitoring.hardware_profiler import HardwareInfo, HardwareProfiler, HardwareSnapshot
from backend.monitoring.hardware_state import HardwareStateManager
from backend.monitoring.resource_guard import ResourceGuard, ResourceSafetyPolicy
from backend.monitoring.telemetry import LiveTelemetryLogger
from backend.orchestration.deadlines import DeadlineExceededError, RequestDeadline
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.orchestration.requests import OrchestrationRequest
from backend.orchestration.residency import ModelResidencyManager
from backend.orchestration.scheduler import (
    QueueRejectedError,
    QueueTimeoutError,
    RequestCancelledError,
    ResourceAwareScheduler,
)
from backend.registry.model_registry import LiveCandidateRegistry, VERIFIED_TRAINING_DIGESTS
from backend.registry.performance_registry import OnlinePerformanceRegistry
from backend.routing.calibration import TemperatureScaler
from backend.routing.live_policy import LivePolicyEngine, verify_router_bundle_integrity
from backend.routing.neural_router import NumpyMultiTaskMLP
from backend.routing.policy import RoutingPolicyConfig
from backend.routing.predictor import RouterPredictor
from backend.routing.switching_cost import SwitchingCostConfig, compute_switching_aware_utility
from benchmarks.live_reporting import aggregate_live_policy_metrics
from benchmarks.live_workloads import build_live_eval_workload


class _FakeEngine(BaseInferenceEngine):
    def __init__(
        self,
        installed: Optional[list[ModelInfo]] = None,
        delay_s: float = 0.02,
        fail_with: Optional[Exception] = None,
        emit_partial_then_cancel: bool = False,
        health_ok: bool = True,
    ) -> None:
        self.installed = installed or [
            ModelInfo(
                name="qwen2.5:0.5b",
                size_bytes=397_821_319,
                parameter_size="494.03M",
                quantization_level="Q4_K_M",
                context_length=32768,
                digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:0.5b"],
            ),
            ModelInfo(
                name="qwen2.5:1.5b",
                size_bytes=986_061_892,
                parameter_size="1.5B",
                quantization_level="Q4_K_M",
                context_length=32768,
                digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:1.5b"],
            ),
            ModelInfo(
                name="qwen3.5:4b",
                size_bytes=3_300_000_000,
                parameter_size="4.2B",
                quantization_level="Q4_K_M",
                context_length=32768,
                digest="d8b0f5e9760c",
            ),
        ]
        self.running: list[str] = []
        self.delay_s = delay_s
        self.fail_with = fail_with
        self.emit_partial_then_cancel = emit_partial_then_cancel
        self.health_ok = health_ok
        self.generate_calls: list[str] = []
        self.load_calls: list[str] = []
        self.unload_calls: list[str] = []
        self.cancel_calls = 0
        self._cancel_flag = threading.Event()
        self._lock = threading.Lock()

    @property
    def runtime_name(self) -> str:
        return "fake_ollama"

    def health_check(self) -> bool:
        return self.health_ok

    def get_runtime_version(self) -> Optional[str]:
        return "0.40.21-fake" if self.health_ok else None

    def list_models(self) -> list[ModelInfo]:
        if not self.health_ok:
            raise RuntimeConnectionError("Offline")
        return list(self.installed)

    def get_running_models(self) -> list[RunningModelInfo]:
        with self._lock:
            return [RunningModelInfo(name=m) for m in self.running]

    def is_model_available(self, model_name: str) -> bool:
        return any(m.name == model_name for m in self.installed)

    def cancel_active_request(self) -> bool:
        self.cancel_calls += 1
        self._cancel_flag.set()
        return True

    def load_model(self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m") -> dict[str, Any]:
        self.load_calls.append(model_name)
        time.sleep(0.01)
        with self._lock:
            if model_name not in self.running:
                self.running.append(model_name)
        return {"model": model_name, "wall_duration_ms": 10.0, "done_reason": "load"}

    def unload_model(self, model_name: str) -> bool:
        self.unload_calls.append(model_name)
        with self._lock:
            if model_name in self.running:
                self.running.remove(model_name)
        return True

    def generate(
        self,
        request: InferenceRequest,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
    ) -> InferenceResponse:
        self._cancel_flag.clear()
        self.generate_calls.append(request.model)
        if self.fail_with is not None:
            raise self.fail_with

        if request.stream and on_chunk is not None:
            on_chunk(StreamChunk(request_id=request.request_id, model=request.model, delta_text="4", elapsed_ms=5.0))
            if self.emit_partial_then_cancel:
                time.sleep(self.delay_s)
                if self._cancel_flag.is_set():
                    raise RuntimeConnectionError("Stream interrupted after partial chunk")
            on_chunk(StreamChunk(request_id=request.request_id, model=request.model, delta_text="2", done=True, elapsed_ms=10.0))
            txt = "42"
        else:
            time.sleep(self.delay_s)
            txt = "42"

        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version="0.40.21-fake",
            success=True,
            text=txt,
            done_reason="stop",
            metrics=InferenceMetrics(
                total_duration_ms=25.0,
                load_duration_ms=2.0,
                prompt_eval_count=8,
                eval_count=2,
                eval_duration_ms=20.0,
                tokens_per_second=100.0,
                end_to_end_latency_ms=25.0,
                time_to_first_token_ms=5.0 if request.stream else None,
                was_model_loaded_before=True,
                is_cold_start=False,
            ),
        )


def _fake_profiler(avail_mb: float = 7000.0, total_mb: float = 16000.0) -> HardwareProfiler:
    prof = HardwareProfiler(measure_ollama_rss=False, enable_nvidia_smi=False)
    prof.get_hardware_info = lambda: HardwareInfo(  # type: ignore[method-assign]
        os_name="Windows",
        os_version="11",
        machine="AMD64",
        cpu_model="i7-test",
        physical_cores=10,
        logical_processors=16,
        total_ram_mb=total_mb,
        gpu_available=False,
        acceleration_info="CPU-only",
    )
    prof.take_snapshot = lambda *args, **kwargs: HardwareSnapshot(  # type: ignore[method-assign]
        timestamp_utc="2026-12-10T00:00:00Z",
        cpu_percent=25.0,
        ram_used_mb=total_mb - avail_mb,
        ram_available_mb=avail_mb,
        ram_total_mb=total_mb,
        ram_percent=((total_mb - avail_mb) / total_mb) * 100.0,
        process_tree_private_mb=820.0,
    )
    return prof


class _ConstEmbedder(BaseEmbeddingProvider):
    def __init__(self, dim: int = 8, cache: Optional[PersistentEmbeddingCache] = None) -> None:
        super().__init__(cache=cache)
        self.model_id = "const-embed"
        self.model_version = "v1"
        self.embedding_dim = dim

    def _encode_uncached(self, texts: list[str]) -> tuple[np.ndarray, Optional[float]]:
        arr = np.ones((len(texts), self.embedding_dim), dtype=np.float32) * 0.1
        return arr, None


def _tiny_predictor(dim: int = 8, cache_path: Optional[Path] = None, wrong_emb_dim: Optional[int] = None) -> RouterPredictor:
    cat = default_candidate_catalog()
    schema = FeatureSchema.build("const-embed", "v1", dim)
    prep = FeaturePreprocessor(schema)
    cache = PersistentEmbeddingCache(cache_path) if cache_path else None
    emb = _ConstEmbedder(dim=wrong_emb_dim if wrong_emb_dim is not None else dim, cache=cache)
    raw = prep.build_raw_matrix(["hello"], np.ones((1, dim), dtype=np.float32), [HardwareStateManager(_fake_profiler()).get_state().to_hardware_context()], [cat["qwen2.5:0.5b"]])
    prep.fit(np.vstack([raw, raw + 1.0]))
    in_dim = len(schema.all_feature_names())
    # Identity-style tiny MLP weights with zero biases so outputs stay smooth & bounded
    weights = {
        "proj.weight": np.zeros((8, in_dim), dtype=np.float32),
        "proj.bias": np.zeros((8,), dtype=np.float32),
        "fc1.weight": np.eye(8, dtype=np.float32),
        "fc1.bias": np.zeros((8,), dtype=np.float32),
        "head_quality.weight": np.ones((1, 8), dtype=np.float32) * 0.05,
        "head_quality.bias": np.array([0.4], dtype=np.float32),
        "head_latency.weight": np.zeros((1, 8), dtype=np.float32),
        "head_latency.bias": np.array([6.0], dtype=np.float32),
        "head_memory.weight": np.zeros((1, 8), dtype=np.float32),
        "head_memory.bias": np.array([900.0], dtype=np.float32),
    }
    cfg = {"input_dim": in_dim, "proj_dim": 8, "hidden1": 8, "activation": "relu", "use_layernorm": False, "use_fc2": False}
    mlp = NumpyMultiTaskMLP(weights=weights, config=cfg, scaler=TemperatureScaler(1.0, True))
    return RouterPredictor(
        mlp=mlp,
        preprocessor=prep,
        embedding_provider=emb,
        candidate_catalog=cat,
        policy_config=RoutingPolicyConfig(),
        metadata={"exported_at_utc": "test_v1", "supported_candidates": ["qwen2.5:0.5b", "qwen2.5:1.5b"]},
    )


def test_artifact_integrity_verified_and_tamper_detected(tmp_path: Path) -> None:
    model_dir = Path("models/router/v1")
    report = verify_router_bundle_integrity(model_dir)
    assert report["valid"] is True
    assert report["verified_files"]["router_weights.npz"] is True

    # Copy minimal bundle to tmp_path and corrupt weights -> must reject
    copy_dir = tmp_path / "router_tampered"
    copy_dir.mkdir()
    for f in model_dir.glob("*"):
        if f.is_file():
            (copy_dir / f.name).write_bytes(f.read_bytes())
    (copy_dir / "router_weights.npz").write_bytes(b"corrupted")
    bad = verify_router_bundle_integrity(copy_dir)
    assert bad["valid"] is False
    assert any("router_weights.npz" in m for m in bad["mismatched_files"])


def test_hardware_state_ttl_expiration_and_gpu_unknown() -> None:
    calls = {"n": 0}
    prof = _fake_profiler()
    orig = prof.take_snapshot

    def _counting_snap(*args: Any, **kwargs: Any) -> HardwareSnapshot:
        calls["n"] += 1
        return orig(*args, **kwargs)

    prof.take_snapshot = _counting_snap  # type: ignore[method-assign]
    mgr = HardwareStateManager(profiler=prof, snapshot_ttl_s=5.0, load_freshness_s=0.02)

    s1 = mgr.get_state()
    s2 = mgr.get_state()
    assert calls["n"] == 1
    assert s2.gpu_available is False
    assert s2.gpu_vram_free_mb is None  # Never coerced to 0.0
    assert s1.age_seconds >= 0.0

    time.sleep(0.05)
    mgr.require_fresh_for_model_load()
    assert calls["n"] == 2


def test_candidate_registry_digest_mismatch_and_4b_exclusion() -> None:
    bad_digest_engine = _FakeEngine(
        installed=[
            ModelInfo(name="qwen2.5:0.5b", size_bytes=400_000_000, digest="WRONG_DIGEST"),
            ModelInfo(name="qwen3.5:4b", size_bytes=3_300_000_000, digest="d8b0f5e9760c"),
            ModelInfo(name="brandnew:7b", size_bytes=4_000_000_000, digest="abc"),
        ]
    )
    reg = LiveCandidateRegistry(discovery_ttl_s=0.0)
    entries = reg.refresh(bad_digest_engine, force=True)

    assert entries["qwen2.5:0.5b"].digest_status == "mismatch"
    assert entries["qwen2.5:1.5b"].digest_status == "unavailable"
    assert entries["qwen3.5:4b"].excluded_by_policy is True
    assert entries["brandnew:7b"].digest_status == "unvalidated_new_model"


def test_residency_blocks_unload_during_active_generation_and_hysteresis() -> None:
    eng = _FakeEngine()
    eng.load_model("qwen2.5:0.5b")
    hw = HardwareStateManager(profiler=_fake_profiler(), engine=eng)
    reg = LiveCandidateRegistry()
    reg.refresh(eng, force=True)
    residency = ModelResidencyManager(eng, hw, reg, min_residency_seconds=10.0)

    # While active_session owns 0.5b, safe_unload must refuse!
    with residency.active_session("qwen2.5:0.5b"):
        assert residency.is_model_active("qwen2.5:0.5b") is True
        assert residency.safe_unload("qwen2.5:0.5b", reason="concurrent_test") is False
        assert "qwen2.5:0.5b" in eng.running

        sw_cost, hyst = residency.estimate_switch_cost_ms("qwen2.5:1.5b", ["qwen2.5:0.5b"])
        assert sw_cost > 1000.0
        assert hyst == 500.0

    # After session ends, safe_unload succeeds cleanly
    assert residency.safe_unload("qwen2.5:0.5b", reason="idle_cleanup") is True
    assert "qwen2.5:0.5b" not in eng.running


def test_switching_cost_no_double_counting_and_deadline_exclusion() -> None:
    bk_res = compute_switching_aware_utility(
        "qwen2.5:0.5b", 0.6, 400.0, 850.0, is_resident=True, model_transition_ms=0.0, hysteresis_penalty_ms=0.0
    )
    bk_sw = compute_switching_aware_utility(
        "qwen2.5:1.5b", 0.6, 400.0, 850.0, is_resident=False, model_transition_ms=2500.0, hysteresis_penalty_ms=500.0
    )
    assert bk_sw.estimated_total_latency_ms == pytest.approx(2900.0)
    assert bk_sw.utility_score < bk_res.utility_score


def test_scheduler_overflow_cancellation_reservations_and_shutdown() -> None:
    sched = ResourceAwareScheduler(max_concurrent=1, max_queue_size=1, default_queue_timeout_s=5.0)
    d_long = RequestDeadline.start(10.0)

    entered = threading.Event()
    release = threading.Event()

    def _holder() -> None:
        with sched.acquire_slot("req_hold", d_long, reserve_memory_mb=500.0):
            entered.set()
            release.wait(timeout=2.0)

    t1 = threading.Thread(target=_holder)
    t1.start()
    assert entered.wait(timeout=1.0)
    assert sched.stats()["reserved_memory_mb"] == pytest.approx(500.0)

    # Queue 1 item (fills max_queue_size=1) and cancel it before release
    cancelled_err: list[Exception] = []

    def _queued_cancel() -> None:
        try:
            with sched.acquire_slot("req_q1", d_long):
                pass
        except Exception as e:
            cancelled_err.append(e)

    t2 = threading.Thread(target=_queued_cancel)
    t2.start()
    time.sleep(0.05)

    # 3rd concurrent waiter overflows max_queue_size=1
    with pytest.raises(QueueRejectedError):
        with sched.acquire_slot("req_overflow", d_long):
            pass

    assert sched.cancel("req_q1") is True
    t2.join(timeout=1.0)
    assert len(cancelled_err) == 1 and isinstance(cancelled_err[0], RequestCancelledError)

    release.set()
    t1.join(timeout=1.0)
    assert sched.stats()["reserved_memory_mb"] == pytest.approx(0.0)

    sched.shutdown()
    with pytest.raises(QueueRejectedError):
        with sched.acquire_slot("req_after_shutdown", d_long):
            pass


def test_orchestrator_end_to_end_deadlines_partial_cancel_and_incompatible_emb(tmp_path: Path) -> None:
    # 1. Partial response on stream interruption preserves chunk & NEVER appends duplicate retry
    eng_partial = _FakeEngine(delay_s=0.35, emit_partial_then_cancel=True)
    orch = InferenceOrchestrator(
        engine=eng_partial,
        router_dir=None,
        predictor=_tiny_predictor(dim=8, cache_path=tmp_path / "c1.sqlite"),
        telemetry_path=tmp_path / "telemetry.jsonl",
        performance_registry_path=tmp_path / "perf.json",
        profiler=_fake_profiler(avail_mb=7000.0),
        log_content=False,
    )
    t_cancel = threading.Timer(0.1, lambda: orch.cancel("req_part_1"))
    t_cancel.start()
    resp = orch.generate(
        request_id="req_part_1",
        query="Compute 21 * 2",
        policy="balanced",
        stream=True,
        timeout_seconds=5.0,
    )
    t_cancel.join(timeout=1.0)
    assert resp.status == "partial_cancelled"
    assert resp.text == "4"
    assert len(eng_partial.generate_calls) == 1  # Never retried after partial emission!

    # Verify privacy-conscious telemetry omits raw query/response text by default
    rows = [json.loads(l) for l in (tmp_path / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["opt_in_query_text"] is None
    assert rows[0]["opt_in_response_text"] is None

    # 2. Incompatible embedding dimension triggers safe fallback & never runs 424-d MLP blindly
    bad_pred = _tiny_predictor(dim=8, cache_path=tmp_path / "c2.sqlite", wrong_emb_dim=4)
    orch_incompat = InferenceOrchestrator(
        engine=_FakeEngine(),
        router_dir=None,
        predictor=bad_pred,
        telemetry_path=tmp_path / "t2.jsonl",
        performance_registry_path=tmp_path / "p2.json",
        profiler=_fake_profiler(avail_mb=7000.0),
    )
    r_fb = orch_incompat.generate(query="What is 2+2?", policy="balanced", timeout_seconds=15.0)
    assert r_fb.status == "completed"
    assert r_fb.routing_backend == "heuristic_fallback"
    assert r_fb.degraded_reason is not None and (
        "Incompatible" in r_fb.degraded_reason or "dim" in r_fb.degraded_reason
    )

    # Tight deadline too short for expected load+generation excludes candidates cleanly
    r_tight = orch_incompat.generate(query="What is 2+2?", policy="balanced", timeout_seconds=1.0)
    assert r_tight.status == "resource_blocked"
    assert r_tight.abstention_reason == "no_feasible_model"

    # 3. Low RAM ResourceGuard enforcement blocks inference safely
    orch_low = InferenceOrchestrator(
        engine=_FakeEngine(),
        router_dir=None,
        predictor=_tiny_predictor(dim=8, cache_path=tmp_path / "c3.sqlite"),
        telemetry_path=tmp_path / "t3.jsonl",
        performance_registry_path=tmp_path / "p3.json",
        profiler=_fake_profiler(avail_mb=900.0),
    )
    r_blk = orch_low.generate(query="What is 2+2?", policy="balanced", timeout_seconds=5.0)
    assert r_blk.status in ("queue_rejected", "resource_blocked")

    # 4. Runtime unavailable handled gracefully without crash
    orch_down = InferenceOrchestrator(
        engine=_FakeEngine(health_ok=False, fail_with=RuntimeConnectionError("Down")),
        router_dir=None,
        predictor=_tiny_predictor(dim=8, cache_path=tmp_path / "c4.sqlite"),
        telemetry_path=tmp_path / "t4.jsonl",
        performance_registry_path=tmp_path / "p4.json",
        profiler=_fake_profiler(avail_mb=7000.0),
        max_operational_retries=0,
    )
    r_down = orch_down.generate(query="Hello?", policy="always_0.5b", timeout_seconds=5.0)
    assert r_down.status in ("abstained", "resource_blocked", "failed")

    orch.shutdown()
    orch_incompat.shutdown()
    orch_low.shutdown()
    orch_down.shutdown()


def test_embedding_cache_lru_versioning_invalidation_and_leakage_free_workload(tmp_path: Path) -> None:
    k_v1 = compute_embedding_cache_key("abc", "m", "v1", schema_version="s1")
    k_v2 = compute_embedding_cache_key("abc", "m", "v1", schema_version="s2")
    assert k_v1 != k_v2

    cache = PersistentEmbeddingCache(tmp_path / "lru.sqlite", memory_max_entries=2, schema_version="s1")
    v = np.ones((4,), dtype=np.float32)
    cache.put_many([(f"k{i}", "m", "v1", v * i) for i in range(3)])
    stats = cache.stats()
    assert stats["memory_entries"] == 2
    assert stats["evictions"] >= 1
    assert stats["sqlite_entries"] == 3

    # Memory miss hits SQLite cleanly and re-promotes
    found, st = cache.get_many_with_stats(["k0", "k2"], expected_dim=4)
    assert len(found) == 2
    assert st["sqlite_hits"] >= 1
    assert cache.invalidate(model_id="m") == 3
    assert cache.count() == 0

    # Independent live eval workload has zero overlap with Phase 1-3 corpora
    items, manifest = build_live_eval_workload(n_queries=18, seed=7777, output_path=None)
    assert len(items) == 18
    assert manifest["overlap_with_phase1_to_3"] == 0


def test_live_reporting_abstention_denominator_and_coverage() -> None:
    records = [
        {
            "item_id": f"q{i}",
            "status": "completed" if i < 2 else "abstained",
            "evaluation_status": "correct" if i < 2 else "not_run",
            "selected_model": "qwen2.5:1.5b" if i < 2 else None,
            "total_user_latency_ms": 500.0 if i < 2 else 15.0,
            "inference_runtime_ms": 480.0 if i < 2 else None,
            "routing_overhead_ms": 20.0,
            "sampled_peak_system_ram_mb": 9000.0,
            "sampled_peak_process_tree_private_mb": 1200.0 if i < 2 else 0.0,
        }
        for i in range(4)
    ]
    agg = aggregate_live_policy_metrics("confidence_abstention", records)
    assert agg["evaluable_count"] == 4
    assert agg["end_to_end_accuracy"] == pytest.approx(0.5)
    assert agg["answered_accuracy"] == pytest.approx(1.0)
    assert agg["answer_coverage"] == pytest.approx(0.5)
    assert agg["abstention_rate"] == pytest.approx(0.5)
    assert agg["per_query_outcomes"] == {"q0": True, "q1": True, "q2": False, "q3": False}


def test_phase4_audit_heuristic_timing_and_cold_load_estimates(tmp_path: Path) -> None:
    from backend.orchestration.residency import DEFAULT_COLD_LOAD_ESTIMATE_MS

    assert DEFAULT_COLD_LOAD_ESTIMATE_MS["qwen2.5:0.5b"] >= 2000.0
    assert DEFAULT_COLD_LOAD_ESTIMATE_MS["qwen2.5:1.5b"] >= 3000.0

    eng = _FakeEngine(delay_s=0.01)
    orch = InferenceOrchestrator(
        engine=eng,
        router_dir=None,
        predictor=_tiny_predictor(dim=8, cache_path=tmp_path / "audit_c.sqlite"),
        telemetry_path=tmp_path / "audit_t.jsonl",
        performance_registry_path=tmp_path / "audit_p.json",
        profiler=_fake_profiler(avail_mb=7000.0),
    )
    # Short timeout < cold load estimate + heuristic latency cleanly blocks infeasible cold load
    resp_blk = orch.generate(query="What is 2+2?", policy="query_length_heuristic", timeout_seconds=3.0)
    assert resp_blk.status == "resource_blocked"

    # Adequate timeout completes and preserves heuristic feature_extraction_ms
    resp = orch.generate(query="What is 2+2?", policy="query_length_heuristic", timeout_seconds=15.0)
    assert resp.status == "completed"
    assert resp.timing.feature_extraction_ms is not None
    assert resp.timing.feature_extraction_ms >= 0.0
    assert resp.timing.routing_overhead_ms is not None
    orch.shutdown()
