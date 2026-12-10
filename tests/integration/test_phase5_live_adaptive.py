"""Bounded live integration test verifying Phase 5 verification, recovery, and caching on local Ollama."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.inference.ollama_client import OllamaInferenceEngine
from backend.orchestration.orchestrator import InferenceOrchestrator


@pytest.mark.integration
def test_live_phase5_verification_recovery_and_exact_cache(tmp_path: Path) -> None:
    eng = OllamaInferenceEngine()
    try:
        if not eng.health_check():
            pytest.skip("Ollama service not reachable locally.")
        installed = {m.name for m in eng.list_models()}
        if not {"qwen2.5:0.5b", "qwen2.5:1.5b"}.issubset(installed):
            pytest.skip("Lightweight candidate models not installed.")
    finally:
        eng.close()

    orch = InferenceOrchestrator(
        router_dir=Path("models/router/v1"),
        embedding_cache_path=Path("data/embedding_cache.sqlite"),
        exact_cache_path=tmp_path / "live_exact.sqlite",
        semantic_cache_path=tmp_path / "live_sem.sqlite",
        telemetry_path=tmp_path / "live_telemetry.jsonl",
        performance_registry_path=tmp_path / "live_perf.json",
        persist_response_cache_default=False,
        semantic_cache_enabled_default=False,
    )
    try:
        # 1. Exact verification + fallback on arithmetic (known historical 0.5b hazard: 24 * 16)
        r1 = orch.generate(
            query="Compute 24 multiplied by 16. Respond with ONLY the integer.",
            policy="small_first_fallback",
            max_output_tokens=48,
            num_ctx=1024,
            temperature=0.0,
            timeout_seconds=60.0,
            use_exact_response_cache=True,
            namespace="live_it_p5",
        )
        assert r1.status == "completed"
        assert "384" in r1.text or r1.final_source == "deterministic_solver"
        assert r1.final_verification is not None
        assert r1.attempt_count >= 1

        # 2. Exact memory response cache hit on identical query/policy (when LLM-generated & admitted)
        r_hit_seed = orch.generate(
            query="What is 12 plus 8? Output ONLY the number.",
            policy="adaptive",
            max_output_tokens=32,
            timeout_seconds=60.0,
            use_exact_response_cache=True,
            namespace="live_it_p5",
        )
        assert r_hit_seed.status == "completed"
        r_hit = orch.generate(
            query="What is 12 plus 8? Output ONLY the number.",
            policy="adaptive",
            max_output_tokens=32,
            timeout_seconds=60.0,
            use_exact_response_cache=True,
            namespace="live_it_p5",
        )
        assert r_hit.status == "completed"
        assert r_hit.final_source == "exact_cache"
        assert r_hit.attempt_count == 0
        assert r_hit.timing.total_user_latency_ms < 250.0

        # 3. Open-ended query MUST return UNCERTAIN rather than falsely claiming VERIFIED
        r_open = orch.generate(
            query="Briefly explain one trade-off of warm resident local inference.",
            policy="verified",
            max_output_tokens=48,
            timeout_seconds=60.0,
        )
        assert r_open.status == "completed"
        assert r_open.final_verification is not None
        assert r_open.final_verification["status"] in ("UNCERTAIN", "UNSUPPORTED")
        assert r_open.final_verification["semantic_verified"] is False
    finally:
        orch.shutdown(unload_models=False)
