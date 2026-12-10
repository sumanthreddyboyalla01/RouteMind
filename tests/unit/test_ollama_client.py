"""Unit tests for OllamaInferenceEngine using httpx.MockTransport."""

from __future__ import annotations

import json
import httpx
import pytest

from backend.inference.base import GenerationConfig, InferenceRequest
from backend.inference.exceptions import ModelNotFoundError
from backend.inference.ollama_client import OllamaInferenceEngine


def test_model_discovery_and_version() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5:0.5b",
                            "size": 397000000,
                            "digest": "abc123",
                            "details": {
                                "parameter_size": "0.5B",
                                "quantization_level": "Q4_K_M",
                                "family": "qwen2",
                                "context_length": 32768,
                            },
                            "capabilities": ["completion"],
                        }
                    ]
                },
            )
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with OllamaInferenceEngine(transport=transport) as engine:
        assert engine.health_check() is True
        assert engine.get_runtime_version() == "0.40.21"
        models = engine.list_models()
        assert len(models) == 1
        assert models[0].name == "qwen2.5:0.5b"
        assert models[0].quantization_level == "Q4_K_M"
        assert engine.is_model_available("qwen2.5:0.5b") is True
        assert engine.is_model_available("nonexistent:1b") is False


def test_generate_non_streaming_and_cold_start_detection() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "qwen2.5:0.5b"
            assert body["options"]["num_ctx"] == 2048
            assert body["options"]["num_predict"] == 128
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:0.5b",
                    "response": "846",
                    "done": True,
                    "done_reason": "stop",
                    "total_duration": 1_200_000_000,
                    "load_duration": 600_000_000,
                    "prompt_eval_count": 12,
                    "prompt_eval_duration": 200_000_000,
                    "eval_count": 4,
                    "eval_duration": 400_000_000,
                },
            )
        return httpx.Response(404)

    with OllamaInferenceEngine(transport=httpx.MockTransport(handler)) as engine:
        resp = engine.generate(
            InferenceRequest(
                model="qwen2.5:0.5b",
                prompt="What is 47 * 18?",
                generation=GenerationConfig(num_ctx=2048, num_predict=128),
            )
        )
    assert resp.success is True
    assert resp.text == "846"
    assert resp.metrics.is_cold_start is True
    assert resp.metrics.was_model_loaded_before is False
    assert resp.metrics.tokens_per_second == pytest.approx(10.0)
    assert resp.metrics.time_to_first_token_ms is None


def test_generate_streaming_measures_ttft() -> None:
    ndjson_lines = [
        json.dumps({"model": "qwen2.5:0.5b", "response": "4", "done": False}),
        json.dumps({"model": "qwen2.5:0.5b", "response": "2", "done": False}),
        json.dumps(
            {
                "model": "qwen2.5:0.5b",
                "response": "",
                "done": True,
                "done_reason": "stop",
                "total_duration": 500_000_000,
                "eval_count": 2,
                "eval_duration": 200_000_000,
            }
        ),
    ]
    stream_body = ("\n".join(ndjson_lines) + "\n").encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:0.5b"}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, content=stream_body)
        return httpx.Response(404)

    chunks_seen = []
    with OllamaInferenceEngine(transport=httpx.MockTransport(handler)) as engine:
        resp = engine.generate(
            InferenceRequest(model="qwen2.5:0.5b", prompt="6*7?", stream=True),
            on_chunk=chunks_seen.append,
        )
    assert resp.success is True
    assert resp.text == "42"
    assert resp.metrics.is_cold_start is False
    assert resp.metrics.time_to_first_token_ms is not None
    assert resp.metrics.time_to_first_token_ms >= 0.0
    assert len(chunks_seen) == 3
    assert chunks_seen[-1].done is True


def test_timeout_retries_and_preserves_failure() -> None:
    calls = {"generate": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            calls["generate"] += 1
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(404)

    with OllamaInferenceEngine(
        transport=httpx.MockTransport(handler),
        max_retries=1,
        retry_backoff_s=0.0,
    ) as engine:
        resp = engine.generate(InferenceRequest(model="qwen2.5:0.5b", prompt="hi"))

    assert calls["generate"] == 2
    assert resp.success is False
    assert resp.error_type == "InferenceTimeoutError"
    assert resp.metrics.attempts == 2
    assert resp.metrics.tokens_per_second is None


def test_invalid_model_404_not_retried() -> None:
    calls = {"generate": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            calls["generate"] += 1
            return httpx.Response(404, json={"error": "model 'missing:1b' not found"})
        return httpx.Response(404)

    with OllamaInferenceEngine(
        transport=httpx.MockTransport(handler),
        max_retries=2,
        retry_backoff_s=0.0,
    ) as engine:
        resp = engine.generate(InferenceRequest(model="missing:1b", prompt="hi"))
        assert calls["generate"] == 1
        with pytest.raises(ModelNotFoundError):
            engine.load_model("missing:1b")

    assert calls["generate"] == 2
    assert resp.success is False
    assert resp.error_type == "ModelNotFoundError"
    assert resp.metrics.attempts == 1


def test_load_and_unload_model() -> None:
    state = {"loaded": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            models = [{"name": "qwen2.5:0.5b"}] if state["loaded"] else []
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("keep_alive") == 0:
                state["loaded"] = False
            else:
                state["loaded"] = True
            return httpx.Response(
                200,
                json={
                    "response": "",
                    "done": True,
                    "done_reason": "unload" if body.get("keep_alive") == 0 else "load",
                    "load_duration": 100_000_000,
                    "total_duration": 120_000_000,
                },
            )
        return httpx.Response(404)

    with OllamaInferenceEngine(transport=httpx.MockTransport(handler)) as engine:
        load_meta = engine.load_model("qwen2.5:0.5b")
        assert load_meta["done_reason"] == "load"
        assert engine.unload_model("qwen2.5:0.5b") is True
