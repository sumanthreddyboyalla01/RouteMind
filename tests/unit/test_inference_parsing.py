"""Unit tests for Ollama timing, throughput, and cold/warm-start metric parsing."""

from __future__ import annotations

import pytest

from backend.inference.ollama_client import parse_ollama_metrics


def test_parse_ollama_metrics_full_payload() -> None:
    payload = {
        "total_duration": 2_500_000_000,  # 2500 ms
        "load_duration": 400_000_000,    # 400 ms
        "prompt_eval_count": 25,
        "prompt_eval_duration": 500_000_000,  # 500 ms -> 50 tok/s
        "eval_count": 40,
        "eval_duration": 1_600_000_000,  # 1600 ms -> 25 tok/s
    }
    metrics = parse_ollama_metrics(
        payload=payload,
        end_to_end_latency_ms=2520.0,
        time_to_first_token_ms=920.0,
        was_model_loaded_before=True,
        attempts=1,
    )
    assert metrics.total_duration_ms == pytest.approx(2500.0)
    assert metrics.load_duration_ms == pytest.approx(400.0)
    assert metrics.prompt_eval_count == 25
    assert metrics.prompt_eval_duration_ms == pytest.approx(500.0)
    assert metrics.eval_count == 40
    assert metrics.eval_duration_ms == pytest.approx(1600.0)
    assert metrics.tokens_per_second == pytest.approx(25.0)
    assert metrics.prompt_tokens_per_second == pytest.approx(50.0)
    assert metrics.end_to_end_latency_ms == pytest.approx(2520.0)
    assert metrics.time_to_first_token_ms == pytest.approx(920.0)
    assert metrics.was_model_loaded_before is True
    assert metrics.is_cold_start is False


def test_missing_timing_metrics_stay_none_not_zero() -> None:
    payload = {
        "eval_count": 10,
        # Missing total_duration, load_duration, eval_duration, prompt_eval_duration
    }
    metrics = parse_ollama_metrics(
        payload=payload,
        end_to_end_latency_ms=123.4,
        time_to_first_token_ms=None,
        was_model_loaded_before=None,
    )
    assert metrics.total_duration_ms is None
    assert metrics.load_duration_ms is None
    assert metrics.prompt_eval_count is None
    assert metrics.prompt_eval_duration_ms is None
    assert metrics.eval_count == 10
    assert metrics.eval_duration_ms is None
    assert metrics.tokens_per_second is None
    assert metrics.prompt_tokens_per_second is None
    assert metrics.time_to_first_token_ms is None
    assert metrics.is_cold_start is None


def test_zero_eval_duration_does_not_divide_by_zero() -> None:
    payload = {
        "eval_count": 5,
        "eval_duration": 0,
    }
    metrics = parse_ollama_metrics(
        payload=payload,
        end_to_end_latency_ms=15.0,
        was_model_loaded_before=False,
    )
    assert metrics.eval_duration_ms == 0.0
    assert metrics.tokens_per_second is None
    assert metrics.is_cold_start is True
