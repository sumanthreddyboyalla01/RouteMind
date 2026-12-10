"""Phase 7 security hardening, routing margin v2, cache namespace isolation & corpus tests."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.caching.exact_cache import ExactResponseCache, VERIFICATION_VERSION
from backend.caching.admission import CacheAdmissionPolicy
from backend.caching.phase7_validation import (
    build_phase7_adversarial_suite,
    run_phase7_adversarial_validation,
)
from backend.inference.base import BaseInferenceEngine, InferenceMetrics, InferenceRequest, InferenceResponse, ModelInfo, RunningModelInfo, StreamChunk
from backend.monitoring.hardware_profiler import HardwareInfo, HardwareProfiler, HardwareSnapshot
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.registry.model_registry import VERIFIED_TRAINING_DIGESTS
from backend.routing.live_policy import LivePolicyEngine
from backend.routing.policy import CandidatePrediction
from backend.features.extractor import default_candidate_catalog
from backend.monitoring.hardware_state import LiveHardwareState


class _P7MockEngine(BaseInferenceEngine):
    def __init__(self) -> None:
        self.running = ["qwen2.5:0.5b"]
        self.installed = [
            ModelInfo(name="qwen2.5:0.5b", size_bytes=400_000_000, parameter_size="494M", quantization_level="Q4_K_M", digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:0.5b"]),
            ModelInfo(name="qwen2.5:1.5b", size_bytes=980_000_000, parameter_size="1.5B", quantization_level="Q4_K_M", digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:1.5b"]),
        ]
        self.cancel_calls = 0

    @property
    def runtime_name(self) -> str:
        return "mock_p7"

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

    def cancel_active_request(self) -> bool:
        self.cancel_calls += 1
        return True

    def load_model(self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m") -> dict[str, Any]:
        if model_name not in self.running:
            self.running.append(model_name)
        return {"wall_duration_ms": 5.0}

    def unload_model(self, model_name: str) -> bool:
        if model_name in self.running:
            self.running.remove(model_name)
        return True

    def generate(self, request: InferenceRequest, on_chunk: Optional[Any] = None) -> InferenceResponse:
        if request.stream and on_chunk:
            on_chunk(StreamChunk(request_id=request.request_id, delta_text="384", done=False, elapsed_ms=2.0))
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version="0.40.21",
            text="384",
            done_reason="stop",
            success=True,
            metrics=InferenceMetrics(total_duration_ms=10.0, eval_duration_ms=8.0, eval_count=2, tokens_per_second=120.0, end_to_end_latency_ms=10.0),
        )


def _mock_profiler(avail_mb: float = 8500.0) -> HardwareProfiler:
    prof = HardwareProfiler(sample_interval_ms=50.0)
    hw_info = HardwareInfo(os_name="Windows", os_version="11", machine="AMD64", cpu_model="test", physical_cores=10, logical_processors=16, total_ram_mb=16076.0, gpu_available=False, acceleration_info="CPU-only")
    snap = HardwareSnapshot(
        timestamp_utc="2026-12-10T00:00:00Z", cpu_percent=10.0, ram_total_mb=16076.0,
        ram_available_mb=avail_mb, ram_used_mb=16076.0 - avail_mb, ram_percent=round(((16076.0 - avail_mb) / 16076.0) * 100.0, 1),
        ollama_server_rss_mb=50.0, ollama_runner_rss_mb=400.0, process_tree_rss_mb=450.0, process_tree_private_mb=420.0,
    )
    prof.get_hardware_info = lambda: hw_info  # type: ignore[method-assign]
    prof.take_snapshot = lambda **kw: snap  # type: ignore[method-assign]
    return prof


def test_localhost_dns_rebinding_and_origin_null_csrf_blocked(tmp_path: Path) -> None:
    orch = InferenceOrchestrator(
        engine=_P7MockEngine(),
        profiler=_mock_profiler(),
        telemetry_path=tmp_path / "telemetry.jsonl",
        exact_cache_path=tmp_path / "ex.sqlite",
        semantic_cache_path=tmp_path / "sem.sqlite",
        embedding_cache_path=tmp_path / "emb.sqlite",
        performance_registry_path=tmp_path / "perf.json",
    )
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            # DNS rebinding attempt using disallowed Host header
            r_dns = client.get("/api/v1/health", headers={"Host": "evil-attacker.example:8000"})
            assert r_dns.status_code == 403

            # Cross-origin sandboxed null Origin state-changing CSRF attempt
            r_null = client.post("/api/v1/cache/clear", json={"target": "exact"}, headers={"Origin": "null"})
            assert r_null.status_code == 403

            # Stream disconnect frees single-worker slot cleanly for next request
            with client.stream("POST", "/api/v1/inference/stream", json={"query": "24*16", "policy": "always_0.5b", "verified_mode": True}) as s:
                assert s.status_code == 200
            r_next = client.post("/api/v1/inference/generate", json={"query": "24*16", "policy": "always_0.5b"})
            assert r_next.status_code == 200
            assert r_next.json()["status"] == "completed"
        finally:
            orch.shutdown()


def test_exact_cache_namespace_isolation_and_adversarial_deictic_guard(tmp_path: Path) -> None:
    ex = ExactResponseCache(
        db_path=tmp_path / "exact.sqlite",
        admission_policy=CacheAdmissionPolicy(persist_response_content=False),
    )
    from backend.verification.base import VerificationResult
    v = VerificationResult(status="VERIFIED", method="arith", scope="arithmetic_exact", format_valid=True, semantic_verified=True, passed=True, evidence="ok")
    key_alpha, fp_alpha = ExactResponseCache.build_key(
        query="What is 5+5?", model_id="qwen2.5:0.5b", model_digest="d1",
        max_output_tokens=32, num_ctx=1024, temperature=0.0, policy_name="always_0.5b", namespace="tenant_alpha",
    )
    key_beta, _ = ExactResponseCache.build_key(
        query="What is 5+5?", model_id="qwen2.5:0.5b", model_digest="d1",
        max_output_tokens=32, num_ctx=1024, temperature=0.0, policy_name="always_0.5b", namespace="tenant_beta",
    )
    ex.admit_and_store(
        cache_key=key_alpha, source_context_fingerprint=fp_alpha, namespace="tenant_alpha",
        query="What is 5+5?", response_text="10", model_id="qwen2.5:0.5b",
        model_digest="d1", execution_status="completed", done_reason="stop", verification=v,
        generation_settings={"max_output_tokens": 32, "num_ctx": 1024, "temperature": 0.0},
    )
    assert ex.lookup(key_beta).hit is False
    assert ex.lookup(key_alpha).hit is True

    # Deterministic mock embedding mapping identical topic tokens high-cosine to stress guard checks
    def _dummy_emb(txt: str) -> np.ndarray:
        vec = np.ones(16, dtype=np.float32)
        return vec / np.linalg.norm(vec)

    dev_c, eval_c = build_phase7_adversarial_suite()
    assert len(dev_c) == 40 and len(eval_c) == 80
    ev_res = run_phase7_adversarial_validation(_dummy_emb, similarity_threshold=0.85, split="eval")
    assert ev_res["false_positive_reuse"] == 0
    assert ev_res["false_reuse_rate"] == 0.0


def test_switching_aware_v2_margin_gate_prevents_cold_15b_collapse() -> None:
    pe = LivePolicyEngine()
    cat = default_candidate_catalog()
    preds = [
        CandidatePrediction(model_id="qwen2.5:0.5b", p_correct_raw=0.58, p_correct_calibrated=0.58, pred_log_latency=7.5, pred_latency_ms=1800.0, pred_memory_mb=820.0),
        CandidatePrediction(model_id="qwen2.5:1.5b", p_correct_raw=0.63, p_correct_calibrated=0.63, pred_log_latency=7.7, pred_latency_ms=2200.0, pred_memory_mb=1480.0),
    ]
    snap = HardwareSnapshot(
        timestamp_utc="2026-12-10T00:00:00Z", cpu_percent=15.0, ram_total_mb=16000.0,
        ram_available_mb=8500.0, ram_used_mb=7500.0, ram_percent=46.9,
    )
    hw_cold = LiveHardwareState(
        captured_at_utc="now", captured_monotonic=time.monotonic(), ram_total_mb=16000.0,
        ram_available_mb=8500.0, ram_used_mb=7500.0, ram_percent=46.9, cpu_percent=15.0,
        cpu_physical_cores=10, cpu_logical_cores=16, resident_models=[], raw_snapshot=snap,
    )
    dec_v1 = pe.select_from_predictions("switching_aware", preds, hw_cold, {}, cat, require_verified_digest=False)
    dec_v2 = pe.select_from_predictions("switching_aware_v2", preds, hw_cold, {}, cat, require_verified_digest=False)
    assert dec_v1.selected_model == "qwen2.5:1.5b"
    assert dec_v2.selected_model == "qwen2.5:0.5b"
    assert "margin_gate_0.5b" in dec_v2.selection_reason

    # High quality delta (0.78 - 0.35 = 0.43 >= 0.08) + ample RAM still permits 1.5B escalation
    preds_hard = [
        CandidatePrediction(model_id="qwen2.5:0.5b", p_correct_raw=0.35, p_correct_calibrated=0.35, pred_log_latency=7.5, pred_latency_ms=1800.0, pred_memory_mb=820.0),
        CandidatePrediction(model_id="qwen2.5:1.5b", p_correct_raw=0.78, p_correct_calibrated=0.78, pred_log_latency=7.7, pred_latency_ms=2200.0, pred_memory_mb=1480.0),
    ]
    dec_v2_hard = pe.select_from_predictions("switching_aware_v2", preds_hard, hw_cold, {}, cat, require_verified_digest=False)
    assert dec_v2_hard.selected_model == "qwen2.5:1.5b"


def test_phase7_dataset_manifest_zero_overlap_and_integrity() -> None:
    manifest = json.loads(Path("datasets/benchmarks/routemind_final_v7_manifest.json").read_text(encoding="utf-8"))
    assert manifest["corpus_version"] == "routemind_final_v7"
    assert manifest["total_unique"] == 300
    assert manifest["dev_count"] == 102
    assert manifest["eval_count"] == 198
    assert manifest["overlap_with_phase1_to_6"] == 0
    assert manifest["near_dup_dev_eval"] == 0
    assert manifest["internal_duplicates_removed"] == 0
