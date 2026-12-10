"""Unit tests for benchmark runner, metrics aggregation, and result serialization."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from backend.evaluation.dataset import load_benchmark_dataset
from backend.inference.base import (
    BaseInferenceEngine,
    InferenceMetrics,
    InferenceRequest,
    InferenceResponse,
    ModelInfo,
    RunningModelInfo,
    StreamChunk,
)
from backend.monitoring.hardware_profiler import GpuProbeResult, HardwareProfiler
from benchmarks.runner import BenchmarkRunConfig, BenchmarkRunner, select_benchmark_items


class FakeInferenceEngine(BaseInferenceEngine):
    """Deterministic fake engine used strictly for isolated unit testing of runner/reporting."""

    def __init__(self) -> None:
        self.unload_calls: list[str] = []
        self.load_calls: list[str] = []

    @property
    def runtime_name(self) -> str:
        return "fake-ollama"

    def health_check(self) -> bool:
        return True

    def get_runtime_version(self) -> Optional[str]:
        return "0.40.21-test"

    def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(name="fake:0.5b")]

    def get_running_models(self) -> list[RunningModelInfo]:
        return []

    def is_model_available(self, model_name: str) -> bool:
        return model_name == "fake:0.5b"

    def load_model(
        self, model_name: str, num_ctx: int = 2048, keep_alive: str | int = "5m"
    ) -> dict[str, Any]:
        self.load_calls.append(model_name)
        return {"model": model_name, "load_duration_ms": 100.0}

    def unload_model(self, model_name: str) -> bool:
        self.unload_calls.append(model_name)
        return True

    def generate(
        self,
        request: InferenceRequest,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
    ) -> InferenceResponse:
        # Simulate one failure on arith_001 and correct answer on others
        if "47 * 18" in request.prompt:
            return InferenceResponse(
                request_id=request.request_id,
                model=request.model,
                runtime=self.runtime_name,
                runtime_version="0.40.21-test",
                success=False,
                error_type="InferenceTimeoutError",
                error_message="Simulated timeout",
                metrics=InferenceMetrics(
                    end_to_end_latency_ms=1000.0,
                    was_model_loaded_before=False,
                    attempts=1,
                ),
            )
        # Return matching response for simple known prompts
        text = "positive"
        if "add_two" in request.prompt:
            text = "def add_two(a, b):\n    return a + b"
        elif "47 * 18" not in request.prompt and "1440 / 16" in request.prompt:
            text = "90"
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version="0.40.21-test",
            success=True,
            text=text,
            done_reason="stop",
            metrics=InferenceMetrics(
                total_duration_ms=120.0,
                load_duration_ms=20.0,
                prompt_eval_count=10,
                prompt_eval_duration_ms=30.0,
                eval_count=5,
                eval_duration_ms=50.0,
                tokens_per_second=100.0,
                end_to_end_latency_ms=125.0,
                was_model_loaded_before=True,
                is_cold_start=False,
            ),
        )


def test_deterministic_selection() -> None:
    items = load_benchmark_dataset(Path("datasets/benchmarks/dev_v1.jsonl"))
    s1 = select_benchmark_items(items, limit=6, seed=42, strategy="stratified")
    s2 = select_benchmark_items(items, limit=6, seed=42, strategy="stratified")
    assert [i.id for i in s1] == [i.id for i in s2]
    assert len({i.category for i in s1}) == 6


def test_runner_serializes_all_artifacts_and_preserves_failures(tmp_path: Path) -> None:
    dataset_file = tmp_path / "mini.jsonl"
    dataset_file.write_text(
        "\n".join(
            [
                '{"id": "arith_001", "category": "arithmetic", "prompt": "What is 47 * 18?", "reference_answer": 846, "verification_spec": {}, "evaluation_method": "numeric", "difficulty": "easy", "max_tokens": 128, "dataset_version": "mini_v1"}',
                '{"id": "cls_001", "category": "text_classification", "prompt": "Classify positive", "reference_answer": "positive", "verification_spec": {"allowed_labels": ["positive", "negative"]}, "evaluation_method": "classification", "difficulty": "easy", "max_tokens": 128, "dataset_version": "mini_v1"}',
                '{"id": "code_001", "category": "basic_coding", "prompt": "Write add_two", "reference_answer": null, "verification_spec": {"function_name": "add_two", "test_cases": [{"args": [1, 2], "expected": 3}]}, "evaluation_method": "code_test_cases", "difficulty": "easy", "max_tokens": 256, "dataset_version": "mini_v1"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    engine = FakeInferenceEngine()
    profiler = HardwareProfiler(
        sample_interval_ms=25.0,
        gpu_probe_fn=lambda: GpuProbeResult(available=False, unavailable_reason="test"),
    )
    runner = BenchmarkRunner(engine=engine, profiler=profiler)
    result = runner.run(
        BenchmarkRunConfig(
            models=["fake:0.5b"],
            dataset_path=dataset_file,
            sample_strategy="sequential",
            output_dir=tmp_path / "results",
            mode="warm",
        )
    )

    paths = {k: Path(v) for k, v in result["paths"].items()}
    for p in paths.values():
        assert p.exists(), f"Missing expected artifact: {p}"

    # Verify JSONL has all 3 records including the timeout failure
    jsonl_lines = paths["jsonl"].read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 3
    parsed_recs = [json.loads(line) for line in jsonl_lines]
    assert parsed_recs[0]["inference_success"] is False
    assert parsed_recs[0]["error_type"] == "InferenceTimeoutError"
    assert parsed_recs[1]["evaluation_status"] == "correct"
    assert parsed_recs[2]["evaluation_status"] == "unevaluated"

    # Verify CSV has header + 3 rows
    with paths["csv"].open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3

    # Verify summary metrics separate completed_accuracy from end_to_end_success_rate
    summary = json.loads(paths["summary_json"].read_text(encoding="utf-8"))
    ov = summary["groups"][0]["overall"]
    assert ov["total_requests"] == 3
    assert ov["completed_requests"] == 2
    assert ov["failed_requests"] == 1
    assert ov["timeout_requests"] == 1
    assert ov["unevaluated_count"] == 1
    assert ov["evaluated_completed_count"] == 1
    assert ov["completed_accuracy"] == pytest.approx(1.0)
    assert ov["end_to_end_success_rate"] == pytest.approx(2.0 / 3.0)
    assert ov["end_to_end_evaluated_accuracy"] == pytest.approx(0.5)
