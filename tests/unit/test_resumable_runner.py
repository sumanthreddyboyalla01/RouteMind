"""Unit tests for resumable checkpointing, duplicate prevention, and resource halts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from backend.inference.base import (
    BaseInferenceEngine,
    InferenceMetrics,
    InferenceRequest,
    InferenceResponse,
    ModelInfo,
    RunningModelInfo,
    StreamChunk,
)
from backend.monitoring.hardware_profiler import GpuProbeResult, HardwareProfiler, HardwareSnapshot
from backend.monitoring.resource_guard import ResourceSafetyPolicy
from benchmarks.runner import BenchmarkRunConfig, BenchmarkRunner


class ScriptedEngine(BaseInferenceEngine):
    def __init__(self, fail_item_id: Optional[str] = None) -> None:
        self.fail_item_id = fail_item_id
        self.calls: list[str] = []
        self.unload_calls: list[str] = []

    @property
    def runtime_name(self) -> str:
        return "scripted"

    def health_check(self) -> bool:
        return True

    def get_runtime_version(self) -> Optional[str]:
        return "0.40.21-scripted"

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(name="m1", digest="sha256:aaa", size_bytes=200 * 1024 * 1024)]

    def get_running_models(self) -> list[RunningModelInfo]:
        return []

    def is_model_available(self, model_name: str) -> bool:
        return model_name == "m1"

    def load_model(self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m") -> dict[str, Any]:
        return {"model": model_name, "wall_duration_ms": 5.0}

    def unload_model(self, model_name: str) -> bool:
        self.unload_calls.append(model_name)
        return True

    def generate(
        self,
        request: InferenceRequest,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
    ) -> InferenceResponse:
        self.calls.append(request.prompt)
        if self.fail_item_id and self.fail_item_id in request.prompt:
            return InferenceResponse(
                request_id=request.request_id,
                model=request.model,
                runtime=self.runtime_name,
                success=False,
                error_type="InferenceTimeoutError",
                error_message="forced fail",
                metrics=InferenceMetrics(end_to_end_latency_ms=10.0),
            )
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            success=True,
            text="42",
            done_reason="stop",
            metrics=InferenceMetrics(
                total_duration_ms=20.0,
                eval_count=2,
                eval_duration_ms=10.0,
                tokens_per_second=200.0,
                end_to_end_latency_ms=22.0,
                was_model_loaded_before=True,
                is_cold_start=False,
            ),
        )


def _write_mini_dataset(path: Path) -> None:
    lines = []
    for i in range(4):
        lines.append(
            json.dumps(
                {
                    "id": f"item_{i}",
                    "category": "arithmetic",
                    "prompt": f"Question {i}: what is 42?",
                    "reference_answer": 42,
                    "verification_spec": {"tolerance": 1e-6},
                    "evaluation_method": "numeric",
                    "difficulty": "easy",
                    "max_tokens": 64,
                    "dataset_version": "mini_v1",
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_budget_interrupt_and_resume_without_duplicates(tmp_path: Path) -> None:
    ds_path = tmp_path / "ds.jsonl"
    _write_mini_dataset(ds_path)
    out_dir = tmp_path / "results"

    engine1 = ScriptedEngine()
    profiler = HardwareProfiler(
        sample_interval_ms=30.0,
        gpu_probe_fn=lambda: GpuProbeResult(available=False, unavailable_reason="none"),
        measure_ollama_rss=False,
    )
    cfg = BenchmarkRunConfig(
        models=["m1"],
        dataset_path=ds_path,
        sample_strategy="sequential",
        output_dir=out_dir,
        max_requests=2,
        safety_policy=ResourceSafetyPolicy(abort_on_critical_pressure=False),
    )
    res1 = BenchmarkRunner(engine1, profiler).run(cfg)
    assert res1["status"] == "interrupted_budget"
    exp_dir = Path(res1["output_dir"])
    assert len((exp_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    ckpt = json.loads((exp_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert len(ckpt["completed_keys"]) == 2

    # Resume with full budget -> should execute only the remaining 2 items
    engine2 = ScriptedEngine()
    cfg_resume = cfg.model_copy(update={"max_requests": None})
    res2 = BenchmarkRunner(engine2, profiler).run(cfg_resume, resume_experiment_dir=exp_dir)
    assert res2["status"] == "completed"
    assert len(engine2.calls) == 2

    lines = (exp_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    item_ids = [json.loads(l)["item_id"] for l in lines]
    assert item_ids == ["item_0", "item_1", "item_2", "item_3"]


def test_incompatible_resume_configuration_rejected(tmp_path: Path) -> None:
    ds_path = tmp_path / "ds.jsonl"
    _write_mini_dataset(ds_path)
    out_dir = tmp_path / "results"
    profiler = HardwareProfiler(
        gpu_probe_fn=lambda: GpuProbeResult(available=False, unavailable_reason="none"),
        measure_ollama_rss=False,
    )
    cfg = BenchmarkRunConfig(
        models=["m1"],
        dataset_path=ds_path,
        output_dir=out_dir,
        max_requests=1,
        safety_policy=ResourceSafetyPolicy(abort_on_critical_pressure=False),
    )
    res1 = BenchmarkRunner(ScriptedEngine(), profiler).run(cfg)
    exp_dir = Path(res1["output_dir"])

    bad_cfg = cfg.model_copy(update={"num_ctx": 1024, "max_requests": None})
    with pytest.raises(ValueError, match="Incompatible resume configuration"):
        BenchmarkRunner(ScriptedEngine(), profiler).run(bad_cfg, resume_experiment_dir=exp_dir)


def test_resource_guard_interrupts_benchmark_and_unloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_path = tmp_path / "ds.jsonl"
    _write_mini_dataset(ds_path)
    profiler = HardwareProfiler(
        sample_interval_ms=30.0,
        gpu_probe_fn=lambda: GpuProbeResult(available=False, unavailable_reason="none"),
        measure_ollama_rss=False,
    )
    # Allow pre-load check (snapshot 1), then simulate critical RAM pressure during/after item 0
    calls = {"n": 0}

    def fake_snap(*_a, **_kw) -> HardwareSnapshot:
        calls["n"] += 1
        if calls["n"] <= 2:
            return HardwareSnapshot(
                timestamp_utc="2026-12-09T00:00:00+00:00",
                cpu_percent=30.0,
                ram_used_mb=10000.0,
                ram_available_mb=6000.0,
                ram_total_mb=16000.0,
                ram_percent=62.5,
            )
        return HardwareSnapshot(
            timestamp_utc="2026-12-09T00:00:00+00:00",
            cpu_percent=50.0,
            ram_used_mb=15500.0,
            ram_available_mb=500.0,
            ram_total_mb=16000.0,
            ram_percent=96.9,
        )

    monkeypatch.setattr(profiler, "take_snapshot", fake_snap)
    engine = ScriptedEngine()
    cfg = BenchmarkRunConfig(
        models=["m1"],
        dataset_path=ds_path,
        output_dir=tmp_path / "results",
        safety_policy=ResourceSafetyPolicy(min_available_ram_mb=2048.0, critical_ram_percent=95.0),
    )
    res = BenchmarkRunner(engine, profiler).run(cfg)
    assert res["status"] == "interrupted_resource_guard"
    assert len(engine.calls) == 1
    assert "m1" in engine.unload_calls


def test_retry_failed_on_resume_without_duplicates(tmp_path: Path) -> None:
    ds_path = tmp_path / "ds.jsonl"
    _write_mini_dataset(ds_path)
    out_dir = tmp_path / "results"
    profiler = HardwareProfiler(
        sample_interval_ms=30.0,
        gpu_probe_fn=lambda: GpuProbeResult(available=False, unavailable_reason="none"),
        measure_ollama_rss=False,
    )
    cfg = BenchmarkRunConfig(
        models=["m1"],
        dataset_path=ds_path,
        sample_strategy="sequential",
        output_dir=out_dir,
        safety_policy=ResourceSafetyPolicy(abort_on_critical_pressure=False),
    )
    res1 = BenchmarkRunner(ScriptedEngine(fail_item_id="Question 1"), profiler).run(cfg)
    exp_dir = Path(res1["output_dir"])
    assert res1["summary"]["groups"][0]["overall"]["failed_requests"] == 1

    # Resume with retry_failed=True -> should retry ONLY item_1 and keep total 4 records
    engine2 = ScriptedEngine(fail_item_id=None)
    res2 = BenchmarkRunner(engine2, profiler).run(
        cfg.model_copy(update={"retry_failed": True}),
        resume_experiment_dir=exp_dir,
    )
    assert len(engine2.calls) == 1
    assert res2["summary"]["groups"][0]["overall"]["failed_requests"] == 0
    lines = (exp_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
