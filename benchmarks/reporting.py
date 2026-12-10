"""Aggregation and multi-format experiment reporting for RouteMind benchmarks."""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from backend.evaluation.evaluator import EvaluationResult
from backend.inference.base import InferenceResponse
from backend.monitoring.hardware_profiler import HardwareInfo, HardwareProfileSummary


class BenchmarkRecord(BaseModel):
    """Single logged benchmark execution record combining inference, hardware, and eval."""

    experiment_id: str
    timestamp_utc: str
    model: str
    model_digest: Optional[str] = None
    runtime: str
    runtime_version: Optional[str] = None
    execution_mode: str  # "warm" or "cold"
    repetition: int
    item_id: str
    category: str
    task_category: Optional[str] = None
    split: Optional[str] = None
    difficulty: str
    dataset_version: str
    evaluation_method: str
    prompt_chars: int
    inference_success: bool
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    response_text: str = ""
    thinking_text: Optional[str] = None
    done_reason: Optional[str] = None
    total_duration_ms: Optional[float] = None
    load_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration_ms: Optional[float] = None
    eval_count: Optional[int] = None
    eval_duration_ms: Optional[float] = None
    tokens_per_second: Optional[float] = None
    end_to_end_latency_ms: float
    attempt_latency_ms: Optional[float] = None
    time_to_first_token_ms: Optional[float] = None
    was_model_loaded_before: Optional[bool] = None
    is_cold_start: Optional[bool] = None
    attempts: int = 1
    evaluation_status: str  # "correct", "incorrect", "unevaluated", or "not_run"
    evaluation_passed: Optional[bool] = None
    evaluation_reason: Optional[str] = None
    extracted_answer: Any = None
    reference_answer: Any = None
    evaluation_details: dict[str, Any] = Field(default_factory=dict)
    hardware_measurement_type: str = "sampled_peak"
    memory_before_ram_used_mb: Optional[float] = None
    memory_before_ram_available_mb: Optional[float] = None
    memory_delta_after_mb: Optional[float] = None
    sampled_peak_ram_delta_mb: Optional[float] = None
    sampled_peak_ram_used_mb: Optional[float] = None
    sampled_peak_ram_percent: Optional[float] = None
    sampled_min_ram_available_mb: Optional[float] = None
    sampled_peak_cpu_percent: Optional[float] = None
    sampled_peak_process_rss_mb: Optional[float] = None
    sampled_peak_ollama_rss_mb: Optional[float] = None
    sampled_peak_ollama_server_rss_mb: Optional[float] = None
    sampled_peak_ollama_runner_rss_mb: Optional[float] = None
    sampled_peak_process_tree_rss_mb: Optional[float] = None
    sampled_peak_process_tree_private_mb: Optional[float] = None
    profiling_overhead_ms: Optional[float] = None
    sampled_peak_gpu_utilization_percent: Optional[float] = None
    sampled_peak_gpu_vram_used_mb: Optional[float] = None
    guard_status: Optional[str] = None
    hardware_profile: Optional[HardwareProfileSummary] = None

    @classmethod
    def from_components(
        cls,
        experiment_id: str,
        timestamp_utc: str,
        execution_mode: str,
        repetition: int,
        item_id: str,
        category: str,
        difficulty: str,
        dataset_version: str,
        evaluation_method: str,
        prompt: str,
        response: InferenceResponse,
        evaluation: Optional[EvaluationResult],
        hardware: Optional[HardwareProfileSummary],
        model_digest: Optional[str] = None,
        task_category: Optional[str] = None,
        split: Optional[str] = None,
        guard_status: Optional[str] = None,
    ) -> BenchmarkRecord:
        m = response.metrics
        return cls(
            experiment_id=experiment_id,
            timestamp_utc=timestamp_utc,
            model=response.model,
            model_digest=model_digest,
            runtime=response.runtime,
            runtime_version=response.runtime_version,
            execution_mode=execution_mode,
            repetition=repetition,
            item_id=item_id,
            category=category,
            task_category=task_category or category,
            split=split,
            difficulty=difficulty,
            dataset_version=dataset_version,
            evaluation_method=evaluation_method,
            prompt_chars=len(prompt),
            inference_success=response.success,
            error_type=response.error_type,
            error_message=response.error_message,
            response_text=response.text,
            thinking_text=response.thinking_text,
            done_reason=response.done_reason,
            total_duration_ms=m.total_duration_ms,
            load_duration_ms=m.load_duration_ms,
            prompt_eval_count=m.prompt_eval_count,
            prompt_eval_duration_ms=m.prompt_eval_duration_ms,
            eval_count=m.eval_count,
            eval_duration_ms=m.eval_duration_ms,
            tokens_per_second=m.tokens_per_second,
            end_to_end_latency_ms=m.end_to_end_latency_ms,
            attempt_latency_ms=m.attempt_latency_ms,
            time_to_first_token_ms=m.time_to_first_token_ms,
            was_model_loaded_before=m.was_model_loaded_before,
            is_cold_start=m.is_cold_start,
            attempts=m.attempts,
            evaluation_status=evaluation.status if evaluation else "not_run",
            evaluation_passed=evaluation.passed if evaluation else None,
            evaluation_reason=evaluation.reason if evaluation else response.error_message,
            extracted_answer=evaluation.extracted_answer if evaluation else None,
            reference_answer=evaluation.reference_answer if evaluation else None,
            evaluation_details=evaluation.details if evaluation else {},
            hardware_measurement_type=(
                hardware.measurement_type if hardware else "sampled_peak"
            ),
            memory_before_ram_used_mb=hardware.before.ram_used_mb if hardware else None,
            memory_before_ram_available_mb=(
                hardware.before.ram_available_mb if hardware else None
            ),
            memory_delta_after_mb=hardware.memory_delta_after_mb if hardware else None,
            sampled_peak_ram_delta_mb=(
                hardware.sampled_peak_ram_delta_mb if hardware else None
            ),
            sampled_peak_ram_used_mb=hardware.sampled_peak_ram_used_mb if hardware else None,
            sampled_peak_ram_percent=hardware.sampled_peak_ram_percent if hardware else None,
            sampled_min_ram_available_mb=(
                hardware.sampled_min_ram_available_mb if hardware else None
            ),
            sampled_peak_cpu_percent=hardware.sampled_peak_cpu_percent if hardware else None,
            sampled_peak_process_rss_mb=(
                hardware.sampled_peak_process_rss_mb if hardware else None
            ),
            sampled_peak_ollama_rss_mb=(
                hardware.sampled_peak_ollama_rss_mb if hardware else None
            ),
            sampled_peak_ollama_server_rss_mb=(
                hardware.sampled_peak_ollama_server_rss_mb if hardware else None
            ),
            sampled_peak_ollama_runner_rss_mb=(
                hardware.sampled_peak_ollama_runner_rss_mb if hardware else None
            ),
            sampled_peak_process_tree_rss_mb=(
                hardware.sampled_peak_process_tree_rss_mb if hardware else None
            ),
            sampled_peak_process_tree_private_mb=(
                hardware.sampled_peak_process_tree_private_mb if hardware else None
            ),
            profiling_overhead_ms=hardware.profiling_overhead_ms if hardware else None,
            sampled_peak_gpu_utilization_percent=(
                hardware.sampled_peak_gpu_utilization_percent if hardware else None
            ),
            sampled_peak_gpu_vram_used_mb=(
                hardware.sampled_peak_gpu_vram_used_mb if hardware else None
            ),
            guard_status=guard_status,
            hardware_profile=hardware,
        )


def compute_percentile(values: list[float], percentile: float) -> Optional[float]:
    """Compute linear-interpolated percentile (0..100) without external dependencies."""
    if not values:
        return None
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (percentile / 100.0) * (len(sorted_vals) - 1)
    lower_idx = int(math.floor(rank))
    upper_idx = int(math.ceil(rank))
    if lower_idx == upper_idx:
        return float(sorted_vals[lower_idx])
    weight = rank - lower_idx
    return float(
        sorted_vals[lower_idx] * (1.0 - weight) + sorted_vals[upper_idx] * weight
    )


def _mean_or_none(values: list[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    return statistics.mean(present) if present else None


def _max_or_none(values: list[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    return max(present) if present else None


def _summarize_slice(records: list[BenchmarkRecord]) -> dict[str, Any]:
    total = len(records)
    completed = [r for r in records if r.inference_success]
    failed = [r for r in records if not r.inference_success]
    timeouts = [r for r in failed if r.error_type == "InferenceTimeoutError"]

    evaluated_completed = [
        r for r in completed if r.evaluation_status in {"correct", "incorrect"}
    ]
    unevaluated = [r for r in completed if r.evaluation_status == "unevaluated"]
    correct = [r for r in evaluated_completed if r.evaluation_status == "correct"]

    completed_latencies = [r.end_to_end_latency_ms for r in completed]
    tok_per_sec_vals = [r.tokens_per_second for r in completed]
    ttft_vals = [r.time_to_first_token_ms for r in completed]
    load_vals = [r.load_duration_ms for r in completed]

    evaluable_total = total - len(unevaluated)

    return {
        "total_requests": total,
        "completed_requests": len(completed),
        "failed_requests": len(failed),
        "timeout_requests": len(timeouts),
        "end_to_end_success_rate": (len(completed) / total) if total > 0 else 0.0,
        "failure_rate": (len(failed) / total) if total > 0 else 0.0,
        "timeout_rate": (len(timeouts) / total) if total > 0 else 0.0,
        "evaluated_completed_count": len(evaluated_completed),
        "unevaluated_count": len(unevaluated),
        "correct_count": len(correct),
        "completed_accuracy": (
            (len(correct) / len(evaluated_completed))
            if evaluated_completed
            else None
        ),
        "end_to_end_evaluated_accuracy": (
            (len(correct) / evaluable_total) if evaluable_total > 0 else None
        ),
        "mean_latency_ms": (
            statistics.mean(completed_latencies) if completed_latencies else None
        ),
        "median_latency_ms": (
            statistics.median(completed_latencies) if completed_latencies else None
        ),
        "p95_latency_ms": compute_percentile(completed_latencies, 95.0),
        "mean_tokens_per_second": _mean_or_none(tok_per_sec_vals),
        "mean_ttft_ms": _mean_or_none(ttft_vals),
        "mean_load_duration_ms": _mean_or_none(load_vals),
        "mean_sampled_peak_ram_used_mb": _mean_or_none(
            [r.sampled_peak_ram_used_mb for r in records]
        ),
        "max_sampled_peak_ram_used_mb": _max_or_none(
            [r.sampled_peak_ram_used_mb for r in records]
        ),
        "mean_sampled_peak_ollama_rss_mb": _mean_or_none(
            [r.sampled_peak_ollama_rss_mb for r in records]
        ),
        "max_sampled_peak_ollama_rss_mb": _max_or_none(
            [r.sampled_peak_ollama_rss_mb for r in records]
        ),
        "mean_sampled_peak_process_tree_private_mb": _mean_or_none(
            [r.sampled_peak_process_tree_private_mb for r in records]
        ),
        "max_sampled_peak_process_tree_private_mb": _max_or_none(
            [r.sampled_peak_process_tree_private_mb for r in records]
        ),
        "mean_sampled_peak_cpu_percent": _mean_or_none(
            [r.sampled_peak_cpu_percent for r in records]
        ),
        "mean_sampled_peak_gpu_vram_used_mb": _mean_or_none(
            [r.sampled_peak_gpu_vram_used_mb for r in records]
        ),
        "max_sampled_peak_gpu_vram_used_mb": _max_or_none(
            [r.sampled_peak_gpu_vram_used_mb for r in records]
        ),
    }


def build_experiment_summary(
    experiment_id: str,
    records: list[BenchmarkRecord],
    hardware_info: HardwareInfo,
    config_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate benchmark records by (model, execution_mode), category, and difficulty."""
    grouped: dict[tuple[str, str], list[BenchmarkRecord]] = defaultdict(list)
    for rec in records:
        grouped[(rec.model, rec.execution_mode)].append(rec)

    groups_summary: list[dict[str, Any]] = []
    for (model, mode), group_records in sorted(grouped.items()):
        by_category: dict[str, Any] = {}
        cat_buckets: dict[str, list[BenchmarkRecord]] = defaultdict(list)
        for rec in group_records:
            cat_key = rec.task_category or rec.category
            cat_buckets[cat_key].append(rec)
        for cat, cat_recs in sorted(cat_buckets.items()):
            by_category[cat] = _summarize_slice(cat_recs)

        by_difficulty: dict[str, Any] = {}
        diff_buckets: dict[str, list[BenchmarkRecord]] = defaultdict(list)
        for rec in group_records:
            diff_buckets[rec.difficulty].append(rec)
        for diff, diff_recs in sorted(diff_buckets.items()):
            by_difficulty[diff] = _summarize_slice(diff_recs)

        groups_summary.append(
            {
                "model": model,
                "execution_mode": mode,
                "overall": _summarize_slice(group_records),
                "by_category": by_category,
                "by_difficulty": by_difficulty,
            }
        )

    return {
        "experiment_id": experiment_id,
        "config": config_metadata,
        "hardware": hardware_info.model_dump(),
        "total_records": len(records),
        "groups": groups_summary,
    }


_CSV_COLUMNS = [
    "experiment_id",
    "timestamp_utc",
    "model",
    "model_digest",
    "runtime",
    "runtime_version",
    "execution_mode",
    "repetition",
    "item_id",
    "category",
    "task_category",
    "split",
    "difficulty",
    "dataset_version",
    "evaluation_method",
    "prompt_chars",
    "inference_success",
    "error_type",
    "error_message",
    "done_reason",
    "total_duration_ms",
    "load_duration_ms",
    "prompt_eval_count",
    "prompt_eval_duration_ms",
    "eval_count",
    "eval_duration_ms",
    "tokens_per_second",
    "end_to_end_latency_ms",
    "attempt_latency_ms",
    "time_to_first_token_ms",
    "was_model_loaded_before",
    "is_cold_start",
    "attempts",
    "evaluation_status",
    "evaluation_passed",
    "evaluation_reason",
    "hardware_measurement_type",
    "memory_before_ram_used_mb",
    "memory_before_ram_available_mb",
    "memory_delta_after_mb",
    "sampled_peak_ram_delta_mb",
    "sampled_peak_ram_used_mb",
    "sampled_peak_ram_percent",
    "sampled_min_ram_available_mb",
    "sampled_peak_cpu_percent",
    "sampled_peak_process_rss_mb",
    "sampled_peak_ollama_rss_mb",
    "sampled_peak_ollama_server_rss_mb",
    "sampled_peak_ollama_runner_rss_mb",
    "sampled_peak_process_tree_rss_mb",
    "sampled_peak_process_tree_private_mb",
    "profiling_overhead_ms",
    "sampled_peak_gpu_utilization_percent",
    "sampled_peak_gpu_vram_used_mb",
    "guard_status",
]


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def _fmt_num(val: Optional[float], suffix: str = "") -> str:
    return f"{val:.2f}{suffix}" if val is not None else "N/A"


def render_markdown_summary(summary: dict[str, Any]) -> str:
    """Render a human-readable Markdown summary report from aggregated metrics."""
    cfg = summary.get("config", {})
    hw = summary.get("hardware", {})
    lines: list[str] = [
        f"# RouteMind Benchmark Report — `{summary['experiment_id']}`",
        "",
        "## Experiment Metadata",
        f"- **Timestamp (UTC)**: {cfg.get('timestamp_utc', 'N/A')}",
        f"- **Status**: `{cfg.get('status', 'completed')}`"
        + (f" ({cfg['interrupted_reason']})" if cfg.get("interrupted_reason") else ""),
        f"- **Dataset**: `{cfg.get('dataset_path', 'N/A')}` (version: `{cfg.get('dataset_version', 'N/A')}`, items selected: {cfg.get('selected_items_count', 'N/A')})",
        f"- **Models**: {', '.join(f'`{m}`' for m in cfg.get('models', []))}",
        f"- **Execution Mode**: `{cfg.get('mode', 'N/A')}` | **Repetitions**: {cfg.get('repetitions', 'N/A')} | **Seed**: {cfg.get('seed', 'N/A')}",
        f"- **Generation Params**: `num_ctx={cfg.get('num_ctx')}`, `max_tokens={cfg.get('max_tokens_override') or 'per-item'}`, `temperature={cfg.get('temperature')}`, `stream={cfg.get('stream')}`, `timeout={cfg.get('timeout_s')}s`",
        f"- **Runtime**: `{cfg.get('runtime', 'ollama')}` (version: `{cfg.get('runtime_version') or 'unavailable'}`)",
        "",
        "## Hardware Environment",
        f"- **OS**: {hw.get('os_version', 'N/A')}",
        f"- **CPU**: {hw.get('cpu_model', 'N/A')} ({hw.get('physical_cores')} cores / {hw.get('logical_processors')} logical)",
        f"- **System RAM**: {_fmt_num(hw.get('total_ram_mb'), ' MB')}",
        f"- **GPU / Acceleration**: {hw.get('acceleration_info', 'N/A')}",
        "",
        "## Model Summary",
        "",
        "| Model | Mode | Completed / Total | End-to-End Success | Completed Accuracy | Unevaluated | Mean Latency | Median Latency | P95 Latency | Mean Tok/s | Sampled Peak RAM | Sampled Peak Tree RSS | Sampled Peak Private | Sampled Peak VRAM |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for grp in summary.get("groups", []):
        ov = grp["overall"]
        lines.append(
            f"| `{grp['model']}` | `{grp['execution_mode']}` | "
            f"{ov['completed_requests']}/{ov['total_requests']} | "
            f"{_fmt_pct(ov['end_to_end_success_rate'])} | "
            f"{_fmt_pct(ov['completed_accuracy'])} | "
            f"{ov['unevaluated_count']} | "
            f"{_fmt_num(ov['mean_latency_ms'], ' ms')} | "
            f"{_fmt_num(ov['median_latency_ms'], ' ms')} | "
            f"{_fmt_num(ov['p95_latency_ms'], ' ms')} | "
            f"{_fmt_num(ov['mean_tokens_per_second'], ' tok/s')} | "
            f"{_fmt_num(ov['max_sampled_peak_ram_used_mb'], ' MB')} | "
            f"{_fmt_num(ov['max_sampled_peak_ollama_rss_mb'], ' MB')} | "
            f"{_fmt_num(ov['max_sampled_peak_process_tree_private_mb'], ' MB')} | "
            f"{_fmt_num(ov['max_sampled_peak_gpu_vram_used_mb'], ' MB')} |"
        )

    for grp in summary.get("groups", []):
        lines.extend(
            [
                "",
                f"### Breakdown: `{grp['model']}` (`{grp['execution_mode']}`)",
                "",
                "#### By Task Category",
                "| Category | Completed / Total | Completed Accuracy | Unevaluated | Mean Latency |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat, stats in grp.get("by_category", {}).items():
            lines.append(
                f"| `{cat}` | {stats['completed_requests']}/{stats['total_requests']} | "
                f"{_fmt_pct(stats['completed_accuracy'])} | {stats['unevaluated_count']} | "
                f"{_fmt_num(stats['mean_latency_ms'], ' ms')} |"
            )

        lines.extend(
            [
                "",
                "#### By Difficulty",
                "| Difficulty | Completed / Total | Completed Accuracy | Unevaluated | Mean Latency |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for diff, stats in grp.get("by_difficulty", {}).items():
            lines.append(
                f"| `{diff}` | {stats['completed_requests']}/{stats['total_requests']} | "
                f"{_fmt_pct(stats['completed_accuracy'])} | {stats['unevaluated_count']} | "
                f"{_fmt_num(stats['mean_latency_ms'], ' ms')} |"
            )

    lines.extend(
        [
            "",
            "## Measurement Notes",
            "- `Completed Accuracy` is computed strictly over completed responses whose evaluation method ran (`correct / evaluated_completed_count`), excluding unevaluated items such as deferred code execution.",
            "- `End-to-End Success` measures request completion reliability (`completed_requests / total_requests`).",
            "- Memory figures reflect periodic background sampling (`sampled_peak`), not exact hardware peak counters. Process-tree private memory avoids double-counting shared pages across Ollama server and runner processes. Energy consumption is not measured.",
            "",
        ]
    )
    return "\n".join(lines)


def write_experiment_artifacts(
    output_dir: Path,
    records: list[BenchmarkRecord],
    config_metadata: dict[str, Any],
    summary: dict[str, Any],
    write_jsonl: bool = True,
) -> dict[str, Path]:
    """Persist JSONL (optional if already appended incrementally), CSV, JSON, and Markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "records.jsonl"
    csv_path = output_dir / "records.csv"
    config_path = output_dir / "config.json"
    summary_json_path = output_dir / "summary.json"
    summary_md_path = output_dir / "summary.md"

    if write_jsonl:
        tmp_jsonl = output_dir / "records.jsonl.tmp"
        with tmp_jsonl.open("w", encoding="utf-8") as f_jsonl:
            for rec in records:
                f_jsonl.write(rec.model_dump_json() + "\n")
        tmp_jsonl.replace(jsonl_path)

    tmp_csv = output_dir / "records.csv.tmp"
    with tmp_csv.open("w", encoding="utf-8", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            dumped = rec.model_dump()
            writer.writerow({col: dumped.get(col) for col in _CSV_COLUMNS})
    tmp_csv.replace(csv_path)

    tmp_cfg = output_dir / "config.json.tmp"
    with tmp_cfg.open("w", encoding="utf-8") as f_cfg:
        json.dump(config_metadata, f_cfg, indent=2)
    tmp_cfg.replace(config_path)

    tmp_sum = output_dir / "summary.json.tmp"
    with tmp_sum.open("w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, indent=2)
    tmp_sum.replace(summary_json_path)

    tmp_md = output_dir / "summary.md.tmp"
    with tmp_md.open("w", encoding="utf-8") as f_md:
        f_md.write(render_markdown_summary(summary))
    tmp_md.replace(summary_md_path)

    return {
        "jsonl": jsonl_path,
        "csv": csv_path,
        "config": config_path,
        "summary_json": summary_json_path,
        "summary_md": summary_md_path,
    }
