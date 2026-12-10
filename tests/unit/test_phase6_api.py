"""Comprehensive Phase 6 FastAPI unit tests (isolated mocks + security & path traversal checks)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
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
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.registry.model_registry import VERIFIED_TRAINING_DIGESTS


class _ApiMockEngine(BaseInferenceEngine):
    def __init__(self, health_ok: bool = True, delay_s: float = 0.01) -> None:
        self.health_ok = health_ok
        self.delay_s = delay_s
        self.running = ["qwen2.5:0.5b"]
        self.cancel_called = 0
        self.installed = [
            ModelInfo(name="qwen2.5:0.5b", size_bytes=400_000_000, parameter_size="494M", quantization_level="Q4_K_M", digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:0.5b"]),
            ModelInfo(name="qwen2.5:1.5b", size_bytes=980_000_000, parameter_size="1.5B", quantization_level="Q4_K_M", digest=VERIFIED_TRAINING_DIGESTS["qwen2.5:1.5b"]),
            ModelInfo(name="qwen3.5:4b", size_bytes=3_300_000_000, parameter_size="4.2B", quantization_level="Q4_K_M", digest="d8b0f5e9760c"),
        ]

    @property
    def runtime_name(self) -> str:
        return "mock_api_engine"

    def health_check(self) -> bool:
        return self.health_ok

    def get_runtime_version(self) -> Optional[str]:
        return "0.40.21" if self.health_ok else None

    def list_models(self) -> list[ModelInfo]:
        return list(self.installed)

    def get_running_models(self) -> list[RunningModelInfo]:
        return [RunningModelInfo(name=m) for m in self.running]

    def is_model_available(self, model_name: str) -> bool:
        return any(m.name == model_name for m in self.installed)

    def cancel_active_request(self) -> bool:
        self.cancel_called += 1
        return True

    def load_model(self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m") -> dict[str, Any]:
        if model_name not in self.running:
            self.running.append(model_name)
        return {"wall_duration_ms": 10.0}

    def unload_model(self, model_name: str) -> bool:
        if model_name in self.running:
            self.running.remove(model_name)
        return True

    def generate(self, request: InferenceRequest, on_chunk: Optional[Any] = None) -> InferenceResponse:
        time.sleep(self.delay_s)
        txt = "The invoice number provided is INV-9042." if "invoice" in request.prompt.lower() else "384"
        if request.stream and on_chunk:
            for ch in [txt[: len(txt) // 2], txt[len(txt) // 2 :]]:
                on_chunk(StreamChunk(request_id=request.request_id, model=request.model, delta_text=ch, done=False, elapsed_ms=5.0))
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version="0.40.21",
            text=txt,
            done_reason="stop",
            success=True,
            metrics=InferenceMetrics(
                total_duration_ms=25.0,
                eval_duration_ms=20.0,
                eval_count=6,
                tokens_per_second=80.0,
                end_to_end_latency_ms=25.0,
            ),
        )


def _mock_profiler(avail_mb: float = 8000.0) -> HardwareProfiler:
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
        acceleration_info="CPU-only",
    )
    snap = HardwareSnapshot(
        timestamp_utc="2026-12-10T00:00:00Z",
        cpu_percent=18.0,
        ram_total_mb=16076.0,
        ram_available_mb=avail_mb,
        ram_used_mb=16076.0 - avail_mb,
        ram_percent=((16076.0 - avail_mb) / 16076.0) * 100.0,
        process_tree_private_mb=720.0,
    )
    prof.get_hardware_info = lambda: hw_info  # type: ignore[method-assign]
    prof.take_snapshot = lambda **kw: snap  # type: ignore[method-assign]
    return prof


def _build_test_client(tmp_path: Path, health_ok: bool = True, avail_mb: float = 8000.0) -> tuple[TestClient, InferenceOrchestrator]:
    orch = InferenceOrchestrator(
        engine=_ApiMockEngine(health_ok=health_ok),
        router_dir=None,
        exact_cache_path=tmp_path / "exact.sqlite",
        semantic_cache_path=tmp_path / "sem.sqlite",
        telemetry_path=tmp_path / "tel.jsonl",
        performance_registry_path=tmp_path / "perf.json",
        profiler=_mock_profiler(avail_mb=avail_mb),
    )
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    return TestClient(app), orch


def test_api_health_models_hardware_and_4b_exclusion(tmp_path: Path) -> None:
    client_ctx, orch = _build_test_client(tmp_path)
    with client_ctx as client:
        try:
            r_h = client.get("/api/v1/health")
            assert r_h.status_code == 200
            assert r_h.json()["ollama_reachable"] is True
            assert r_h.headers.get("X-Content-Type-Options") == "nosniff"

            r_hw = client.get("/api/v1/hardware")
            assert r_hw.status_code == 200
            assert r_hw.json()["current"]["gpu_memory_status"] == "Unavailable"

            r_m = client.get("/api/v1/models")
            assert r_m.status_code == 200
            mids = {m["model_id"]: m for m in r_m.json()["models"]}
            assert "qwen3.5:4b" in mids and mids["qwen3.5:4b"]["excluded_by_policy"] is True

            # Refuses loading excluded 4B model cleanly when authorized!
            tok = client.get("/api/v1/auth/session").json()["token"]
            auth_h = {"X-RouteMind-Token": tok}
            r_4b = client.post("/api/v1/models/qwen3.5:4b/load", headers=auth_h)
            assert r_4b.status_code == 403

            # Empty analytics state cleanly returns empty=True
            r_an = client.get("/api/v1/analytics/summary")
            assert r_an.status_code == 200
            assert r_an.json()["empty"] is True
        finally:
            orch.shutdown()


def test_api_generate_stream_verify_explain_and_cache(tmp_path: Path) -> None:
    client_ctx, orch = _build_test_client(tmp_path)
    with client_ctx as client:
        try:
            # Explain without generation
            r_exp = client.post("/api/v1/inference/explain", json={"query": "What is 24 * 16?", "policy": "switching_aware"})
            assert r_exp.status_code == 200
            assert "estimates_only_disclaimer" in r_exp.json()

            # Generate + verify + cache hit
            r_g1 = client.post(
                "/api/v1/inference/generate",
                json={
                    "query": "Extract the invoice number from INV-9042.",
                    "policy": "adaptive",
                    "use_exact_response_cache": True,
                },
            )
            assert r_g1.status_code == 200
            d1 = r_g1.json()
            assert d1["status"] == "completed"
            assert d1["final_verification"]["status"] == "VERIFIED"

            r_g2 = client.post(
                "/api/v1/inference/generate",
                json={
                    "query": "Extract the invoice number from INV-9042.",
                    "policy": "adaptive",
                    "use_exact_response_cache": True,
                },
            )
            assert r_g2.status_code == 200
            assert r_g2.json()["final_source"] == "exact_cache"

            # Cache status & clear
            r_cs = client.get("/api/v1/cache/status")
            assert r_cs.status_code == 200
            assert r_cs.json()["exact_cache"]["persist_response_content"] is False
            tok = client.get("/api/v1/auth/session").json()["token"]
            r_cc = client.post("/api/v1/cache/clear", json={"target": "exact"}, headers={"X-RouteMind-Token": tok})
            assert r_cc.status_code == 200

            # SSE streaming emits genuine typed lifecycle events ending with request.completed
            with client.stream(
                "POST",
                "/api/v1/inference/stream",
                json={"query": "What is 24 * 16?", "policy": "small_first_verified", "verified_mode": False},
            ) as s_resp:
                assert s_resp.status_code == 200
                raw_sse = "".join(chunk for chunk in s_resp.iter_text())
            assert "event: request.accepted" in raw_sse
            assert "event: generation.token" in raw_sse
            assert "event: request.completed" in raw_sse

            # Standalone verification endpoint
            r_v = client.post(
                "/api/v1/verification/check",
                json={"query": "What is 24 multiplied by 16?", "response_text": "480"},
            )
            assert r_v.status_code == 200
            assert r_v.json()["status"] == "INVALID"
            assert r_v.json()["deterministic_answer"] == 384

            # Telemetry analytics populated cleanly WITHOUT exposing raw text
            r_an2 = client.get("/api/v1/analytics/summary")
            assert r_an2.json()["empty"] is False
            r_reqs = client.get("/api/v1/analytics/requests")
            first_rec = r_reqs.json()["items"][0]
            assert "opt_in_query_text" not in first_rec
            assert "opt_in_response_text" not in first_rec
        finally:
            orch.shutdown()


def test_api_security_offline_503_path_traversal_origin_and_size_limits(tmp_path: Path) -> None:
    # 1. Offline Ollama returns strict HTTP 503 (never fabricated answers!)
    client_off_ctx, orch_off = _build_test_client(tmp_path, health_ok=False)
    with client_off_ctx as client_off:
        try:
            r_503 = client_off.post("/api/v1/inference/generate", json={"query": "2+2", "policy": "always_0.5b"})
            assert r_503.status_code == 503
        finally:
            orch_off.shutdown()

    # 2. Path traversal, origin restrictions, oversized payload, invalid settings
    client_ctx, orch = _build_test_client(tmp_path)
    with client_ctx as client:
        try:
            assert client.get("/api/v1/experiments/..%2F..%2Fsecrets").status_code in (400, 404)
            assert client.get("/api/v1/experiments/unknown_exp_xyz").status_code == 404
            assert client.get("/api/v1/experiments/phase5_adaptive_eval/plots/../../secret.png").status_code in (400, 404)
            assert client.get("/api/v1/experiments/phase5_adaptive_eval").status_code == 200
            assert client.get("/api/v1/experiments/demo-bundle").status_code == 200

            # Disallowed external Origin rejected cleanly with HTTP 403
            r_orig = client.post(
                "/api/v1/cache/clear",
                json={"target": "exact"},
                headers={"Origin": "https://evil-site.example"},
            )
            assert r_orig.status_code == 403

            # Oversized body > 128 KB rejected cleanly with HTTP 413
            r_big = client.post(
                "/api/v1/verification/check",
                content="x" * 150_000,
                headers={"Content-Type": "application/json"},
            )
            assert r_big.status_code == 413

            # Invalid settings policy rejected with HTTP 422 when authorized
            tok = client.get("/api/v1/auth/session").json()["token"]
            r_bad_set = client.patch(
                "/api/v1/settings",
                json={"default_timeout_seconds": 99999.0},
                headers={"X-RouteMind-Token": tok},
            )
            assert r_bad_set.status_code == 422

            # Cancel endpoint validates IDs safely
            r_can = client.post("/api/v1/inference/cancel/req_test_123")
            assert r_can.status_code == 200
        finally:
            orch.shutdown()
