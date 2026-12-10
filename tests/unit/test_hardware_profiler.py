"""Unit tests for hardware monitoring and GPU fallback behavior."""

from __future__ import annotations

import time
import pytest

from backend.monitoring import hardware_profiler as hp
from backend.monitoring.hardware_profiler import GpuProbeResult, HardwareProfiler


def test_nvidia_smi_missing_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hp.shutil, "which", lambda _name: None)
    gpu = hp.probe_nvidia_smi()
    assert gpu.available is False
    assert "not found" in (gpu.unavailable_reason or "")


def test_nvidia_smi_csv_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeProc:
        returncode = 0
        stdout = "NVIDIA GeForce GTX 1650, 42, 1280, 2816, 4096\n"
        stderr = ""

    monkeypatch.setattr(hp.shutil, "which", lambda _name: "nvidia-smi")
    monkeypatch.setattr(hp.subprocess, "run", lambda *a, **kw: FakeProc())

    gpu = hp.probe_nvidia_smi()
    assert gpu.available is True
    assert gpu.backend == "nvidia-smi"
    assert gpu.gpu_name == "NVIDIA GeForce GTX 1650"
    assert gpu.utilization_percent == pytest.approx(42.0)
    assert gpu.vram_used_mb == pytest.approx(1280.0)
    assert gpu.vram_free_mb == pytest.approx(2816.0)
    assert gpu.vram_total_mb == pytest.approx(4096.0)


def test_profiler_snapshot_and_monitor_session_without_gpu() -> None:
    profiler = HardwareProfiler(
        sample_interval_ms=30.0,
        gpu_probe_fn=lambda: GpuProbeResult(
            available=False, unavailable_reason="No NVIDIA GPU in test"
        ),
    )
    info = profiler.get_hardware_info()
    assert info.total_ram_mb > 0
    assert info.gpu_available is False
    assert "CPU-only" in info.acceleration_info

    with profiler.monitor_session() as session:
        time.sleep(0.08)

    assert session.summary is not None
    assert session.summary.measurement_type == "sampled_peak"
    assert session.summary.energy_measured is False
    assert session.summary.sample_count >= 2
    assert session.summary.sampled_peak_ram_used_mb > 0
    assert session.summary.sampled_peak_gpu_vram_used_mb is None
