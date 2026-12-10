"""Live integration tests for Phase 4 InferenceOrchestrator against Ollama."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config.settings import get_settings
from backend.inference.ollama_client import OllamaInferenceEngine
from backend.orchestration.orchestrator import InferenceOrchestrator


def _check_live_ollama() -> None:
    settings = get_settings()
    eng = OllamaInferenceEngine(
        base_url=settings.inference.ollama_base_url,
        connect_timeout_s=5.0,
        max_retries=0,
    )
    ok = eng.health_check()
    models = {m.name for m in eng.list_models()} if ok else set()
    eng.close()
    if not ok or not {"qwen2.5:0.5b", "qwen2.5:1.5b"}.issubset(models):
        pytest.skip("Live Ollama with qwen2.5:0.5b and qwen2.5:1.5b required.")


@pytest.mark.integration
def test_live_orchestrator_explain_streaming_and_model_switch(tmp_path: Path) -> None:
    _check_live_ollama()
    orch = InferenceOrchestrator(
        router_dir=Path("models/router/v1"),
        embedding_cache_path=Path("data/embedding_cache.sqlite"),
        telemetry_path=tmp_path / "live_telemetry.jsonl",
        performance_registry_path=tmp_path / "live_perf.json",
        unload_embedding_under_low_ram=True,
    )
    try:
        exp = orch.explain(
            query="What is 2 + 2? Reply with only the number.",
            policy="switching_aware",
        )
        assert exp.abstained is False
        assert exp.selected_model in ("qwen2.5:0.5b", "qwen2.5:1.5b")

        chunks: list[str] = []
        r1 = orch.generate(
            query="Compute 12 * 12. Reply ONLY with the integer.",
            policy="always_0.5b",
            stream=True,
            max_output_tokens=32,
            timeout_seconds=60.0,
            on_chunk=lambda c: chunks.append(c.delta_text),
        )
        assert r1.status == "completed"
        assert r1.selected_model == "qwen2.5:0.5b"
        assert "144" in r1.text
        assert r1.timing.time_to_first_token_ms is not None
        assert len(chunks) >= 1

        # Trigger controlled switch to 1.5b and verify clean unload/load event
        r2 = orch.generate(
            query="Classify sentiment: 'Latency dropped to 200ms and accuracy doubled.' positive or negative?",
            policy="always_1.5b",
            stream=False,
            max_output_tokens=16,
            timeout_seconds=60.0,
        )
        assert r2.status == "completed"
        assert r2.selected_model == "qwen2.5:1.5b"
        assert r2.model_switched is True

        # Neural live policy end-to-end execution
        r3 = orch.generate(
            query="Invoice INV-2026-991 is overdue. Reply ONLY with the invoice ID.",
            policy="switching_aware",
            stream=True,
            max_output_tokens=32,
            timeout_seconds=60.0,
        )
        assert r3.status == "completed"
        assert r3.selected_model in ("qwen2.5:0.5b", "qwen2.5:1.5b")
        assert r3.actual_resources.sampled_peak_process_tree_private_mb is not None
    finally:
        orch.shutdown(unload_models=True)
