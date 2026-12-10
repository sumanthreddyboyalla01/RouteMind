"""Live FastAPI + Ollama integration tests (verifies real generation, extraction, and exact caching)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.inference.ollama_client import OllamaInferenceEngine
from backend.orchestration.orchestrator import InferenceOrchestrator


@pytest.mark.integration
def test_live_fastapi_generate_explain_verify_and_cache(tmp_path: Path) -> None:
    eng = OllamaInferenceEngine()
    try:
        if not eng.health_check():
            pytest.skip("Ollama service not reachable locally.")
    finally:
        eng.close()

    orch = InferenceOrchestrator(
        router_dir=Path("models/router/v1"),
        embedding_cache_path=Path("data/embedding_cache.sqlite"),
        exact_cache_path=tmp_path / "api_live_exact.sqlite",
        semantic_cache_path=tmp_path / "api_live_sem.sqlite",
        telemetry_path=tmp_path / "api_live_tel.jsonl",
        performance_registry_path=tmp_path / "api_live_perf.json",
    )
    app = create_app(orchestrator_override=orch, frontend_dist_dir=None)
    with TestClient(app) as client:
        try:
            r_h = client.get("/api/v1/health")
            assert r_h.status_code == 200
            assert r_h.json()["ollama_reachable"] is True

            # Live extraction + Task A fixed verifier
            r_ext = client.post(
                "/api/v1/inference/generate",
                json={
                    "query": "Extract the invoice number from INV-9042.",
                    "policy": "adaptive",
                    "max_output_tokens": 32,
                    "use_exact_response_cache": True,
                    "namespace": "api_live_it",
                },
            )
            assert r_ext.status_code == 200
            d_ext = r_ext.json()
            assert d_ext["status"] == "completed"
            assert "INV-9042" in d_ext["text"]
            assert d_ext["final_verification"]["status"] == "VERIFIED"

            # Second identical request hits exact memory cache without calling Ollama
            r_hit = client.post(
                "/api/v1/inference/generate",
                json={
                    "query": "Extract the invoice number from INV-9042.",
                    "policy": "adaptive",
                    "max_output_tokens": 32,
                    "use_exact_response_cache": True,
                    "namespace": "api_live_it",
                },
            )
            assert r_hit.status_code == 200
            assert r_hit.json()["final_source"] == "exact_cache"
        finally:
            orch.shutdown(unload_models=False)
