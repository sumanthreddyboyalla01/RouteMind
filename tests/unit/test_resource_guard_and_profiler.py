"""Unit tests for ResourceGuard safety thresholds, process-tree profiling, and Phase 1 fixes."""

from __future__ import annotations

import httpx
import pytest

from backend.inference.ollama_client import OllamaInferenceEngine
from backend.monitoring import hardware_profiler as hp
from backend.monitoring.hardware_profiler import (
    GpuProbeResult,
    HardwareProfileSummary,
    HardwareProfiler,
    HardwareSnapshot,
    _measure_process_tree_memory,
)
from backend.monitoring.resource_guard import ResourceGuard, ResourceSafetyPolicy


def _snap(ram_avail: float = 4096.0, ram_pct: float = 70.0) -> HardwareSnapshot:
    return HardwareSnapshot(
        timestamp_utc="2026-12-09T00:00:00+00:00",
        cpu_percent=20.0,
        ram_used_mb=12000.0,
        ram_available_mb=ram_avail,
        ram_total_mb=16000.0,
        ram_percent=ram_pct,
    )


def test_resource_guard_pre_inference_blocks_low_ram_and_footprint() -> None:
    guard = ResourceGuard(
        ResourceSafetyPolicy(
            min_available_ram_mb=2048.0,
            max_ram_percent=90.0,
            critical_ram_percent=95.0,
            safety_margin_mb=512.0,
        )
    )
    ok = guard.check_pre_inference(_snap(ram_avail=4096.0, ram_pct=70.0))
    assert ok.allowed is True
    assert ok.status == "ok"

    warn = guard.check_pre_inference(_snap(ram_avail=3000.0, ram_pct=91.0))
    assert warn.allowed is True
    assert warn.status == "warning_high_ram"

    low = guard.check_pre_inference(_snap(ram_avail=1500.0, ram_pct=88.0), model_already_loaded=False)
    assert low.allowed is False
    assert low.status == "blocked_low_ram"

    # When already loaded, 1500 MB free is above min_available_ram_loaded_mb (1024 MB)
    loaded_low_ok = guard.check_pre_inference(_snap(ram_avail=1500.0, ram_pct=88.0), model_already_loaded=True)
    assert loaded_low_ok.allowed is True

    loaded_too_low = guard.check_pre_inference(_snap(ram_avail=900.0, ram_pct=88.0), model_already_loaded=True)
    assert loaded_too_low.allowed is False
    assert loaded_too_low.status == "blocked_low_ram"

    crit = guard.check_pre_inference(_snap(ram_avail=2500.0, ram_pct=96.0))
    assert crit.allowed is False
    assert crit.status == "blocked_critical_ram"

    # Model 3.3 GB unloaded does not fit in 3.0 GB free + 512 MB margin
    footprint = guard.check_pre_inference(
        _snap(ram_avail=3000.0, ram_pct=80.0),
        expected_model_size_bytes=3300 * 1024 * 1024,
        model_already_loaded=False,
    )
    assert footprint.allowed is False
    assert footprint.status == "blocked_model_footprint"

    # Already loaded model skips new-load footprint check
    loaded_ok = guard.check_pre_inference(
        _snap(ram_avail=3000.0, ram_pct=80.0),
        expected_model_size_bytes=3300 * 1024 * 1024,
        model_already_loaded=True,
    )
    assert loaded_ok.allowed is True


def test_resource_guard_sustained_pressure_detection() -> None:
    guard = ResourceGuard(
        ResourceSafetyPolicy(
            min_available_ram_mb=2048.0,
            max_ram_percent=90.0,
            critical_ram_percent=96.0,
            sustained_pressure_samples=2,
        )
    )
    pressured_summary = HardwareProfileSummary(
        sample_count=3,
        sample_interval_ms=200.0,
        before=_snap(ram_avail=2500.0, ram_pct=85.0),
        after=_snap(ram_avail=2200.0, ram_pct=91.0),
        sampled_peak_ram_used_mb=14500.0,
        sampled_peak_ram_percent=91.0,
        sampled_min_ram_available_mb=2200.0,
    )
    first = guard.evaluate_post_inference(pressured_summary)
    assert first.allowed is True
    assert first.status == "warning_high_ram"
    assert first.consecutive_pressure_events == 1

    second = guard.evaluate_post_inference(pressured_summary)
    assert second.allowed is False
    assert second.status == "blocked_sustained_pressure"
    assert second.consecutive_pressure_events == 2


def test_process_tree_memory_separation_and_private_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_mem = {
        101: (100 * 1024 * 1024, 40 * 1024 * 1024, "uss"),
        202: (900 * 1024 * 1024, 820 * 1024 * 1024, "uss"),
    }
    monkeypatch.setattr(hp, "_read_pid_memory", lambda pid: fake_mem.get(pid, (None, None, None)))

    tree = _measure_process_tree_memory(server_pids=[101], runner_pids=[202])
    assert tree.ollama_server_rss_mb == pytest.approx(100.0)
    assert tree.ollama_runner_rss_mb == pytest.approx(900.0)
    assert tree.process_tree_rss_mb == pytest.approx(1000.0)
    assert tree.process_tree_private_mb == pytest.approx(860.0)
    assert tree.private_memory_metric == "uss"


def test_profiler_tracks_overhead_and_memory_deltas() -> None:
    profiler = HardwareProfiler(
        sample_interval_ms=30.0,
        gpu_probe_fn=lambda: GpuProbeResult(available=False, unavailable_reason="none"),
        measure_ollama_rss=False,
    )
    with profiler.monitor_session() as sess:
        pass
    assert sess.summary is not None
    assert sess.summary.profiling_overhead_ms >= 0.0
    assert isinstance(sess.summary.memory_delta_after_mb, float)
    assert isinstance(sess.summary.sampled_peak_ram_delta_mb, float)


def test_unload_model_returns_false_when_ps_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True, "done_reason": "unload"})
        if request.url.path == "/api/ps":
            return httpx.Response(500, text="server error")
        return httpx.Response(404)

    with OllamaInferenceEngine(transport=httpx.MockTransport(handler)) as engine:
        assert engine.unload_model("qwen2.5:0.5b") is False
