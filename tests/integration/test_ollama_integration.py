"""Integration tests against the live local Ollama runtime.

These tests never fabricate model responses. If Ollama is unreachable or a requested
local model is not installed, tests skip cleanly with an explicit explanation.
"""

from __future__ import annotations

import pytest

from backend.config.settings import get_settings
from backend.inference.base import GenerationConfig, InferenceRequest
from backend.inference.ollama_client import OllamaInferenceEngine
from backend.monitoring.hardware_profiler import HardwareProfiler


def _get_live_engine() -> OllamaInferenceEngine:
    settings = get_settings()
    engine = OllamaInferenceEngine(
        base_url=settings.inference.ollama_base_url,
        connect_timeout_s=5.0,
        inference_timeout_s=240.0,
        max_retries=0,
    )
    if not engine.health_check():
        engine.close()
        pytest.skip("Local Ollama server is not running on configured URL.")
    return engine


@pytest.mark.integration
def test_ollama_discovery_and_version() -> None:
    engine = _get_live_engine()
    try:
        models = engine.list_models()
        if not models:
            pytest.skip("No local models are installed in Ollama.")
        version = engine.get_runtime_version()
        assert version is not None and len(version) > 0
        assert engine.is_model_available(models[0].name) is True
    finally:
        engine.close()


@pytest.mark.integration
def test_ollama_lightweight_models_streaming_and_process_tree() -> None:
    engine = _get_live_engine()
    profiler = HardwareProfiler(sample_interval_ms=100.0)
    try:
        candidates = ["qwen2.5:0.5b", "qwen2.5:1.5b"]
        available = [m for m in candidates if engine.is_model_available(m)]
        if not available:
            models = engine.list_models()
            if not models:
                pytest.skip("No local models are installed in Ollama.")
            available = [sorted(models, key=lambda m: m.size_bytes or 10**12)[0].name]

        for model_name in available:
            req = InferenceRequest(
                model=model_name,
                prompt="What is 2 + 2? Reply with only the number.",
                stream=True,
                generation=GenerationConfig(
                    num_ctx=1024,
                    num_predict=64,
                    temperature=0.0,
                    seed=42,
                    keep_alive="1m",
                    think=False if "qwen3" in model_name else None,
                ),
            )
            with profiler.monitor_session() as monitor:
                resp = engine.generate(req)

            assert resp.success is True, f"{model_name} failed: {resp.error_message}"
            assert resp.metrics.end_to_end_latency_ms > 0.0
            assert resp.metrics.time_to_first_token_ms is not None
            assert "4" in resp.text
            assert monitor.summary is not None
            assert monitor.summary.sampled_peak_ram_used_mb > 0

            unloaded = engine.unload_model(model_name)
            assert unloaded is True
            profiler.invalidate_pid_cache()
    finally:
        engine.close()
