"""CLI entrypoint for running and resuming RouteMind local LLM benchmarks."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from backend.config.settings import get_settings
from backend.inference.ollama_client import OllamaInferenceEngine
from backend.monitoring.hardware_profiler import HardwareProfiler
from backend.monitoring.resource_guard import ResourceSafetyPolicy
from benchmarks.runner import BenchmarkRunConfig, BenchmarkRunner


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.run",
        description="Run reproducible, resumable local LLM benchmarks with hardware telemetry.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=False,
        help="One or more local Ollama model identifiers (required unless --resume is used).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=settings.default_dataset_path,
        help="Path to JSONL benchmark dataset (Phase 1 or Phase 2 schema).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of questions to evaluate from the dataset.",
    )
    parser.add_argument(
        "--sample-strategy",
        choices=["stratified", "random", "sequential"],
        default="stratified",
        help="How to select items when --limit is smaller than dataset size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling and generation.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Number of repetitions per item.",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=settings.inference.default_num_ctx,
        help="Context window size (tokens).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override maximum generated tokens per request (defaults to per-item limit).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=settings.inference.default_temperature,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=settings.inference.connect_timeout_s,
        help="HTTP connection timeout in seconds.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=settings.inference.inference_timeout_s,
        help="Per-request inference timeout in seconds.",
    )
    parser.add_argument(
        "--mode",
        choices=["warm", "cold", "both"],
        default="warm",
        help="Execution mode: warm-start, cold-start, or both.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable streaming generation to measure time-to-first-token (TTFT).",
    )
    parser.add_argument(
        "--think",
        choices=["auto", "on", "off"],
        default="auto",
        help="Control Ollama thinking mode for reasoning-capable models.",
    )
    parser.add_argument(
        "--randomize-order",
        action="store_true",
        help="Deterministically randomize model and item execution order using --seed.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.default_results_dir,
        help="Parent directory where unique experiment result folders are saved.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Existing experiment_id under --output-dir (or path) to resume safely.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="When resuming, retry previously failed requests.",
    )
    parser.add_argument(
        "--exclude-experiments",
        nargs="+",
        default=[],
        help="Optional existing compatible experiment IDs or dirs whose completed items should be excluded before sampling.",
    )
    parser.add_argument(
        "--min-available-ram-mb",
        type=float,
        default=settings.safety.min_available_ram_mb,
        help="Minimum free system RAM (MB) required before loading an unloaded model.",
    )
    parser.add_argument(
        "--min-available-ram-loaded-mb",
        type=float,
        default=settings.safety.min_available_ram_loaded_mb,
        help="Minimum free system RAM (MB) required while a model is already resident.",
    )
    parser.add_argument(
        "--max-ram-percent",
        type=float,
        default=settings.safety.max_ram_percent,
        help="High-memory warning threshold (percent).",
    )
    parser.add_argument(
        "--critical-ram-percent",
        type=float,
        default=settings.safety.critical_ram_percent,
        help="Critical system RAM threshold (percent) triggering immediate halt.",
    )
    parser.add_argument(
        "--safety-margin-mb",
        type=float,
        default=settings.safety.safety_margin_mb,
        help="Additional free RAM margin (MB) above unloaded model file size.",
    )
    parser.add_argument(
        "--disable-memory-guard",
        action="store_true",
        help="Do not abort automatically on memory pressure thresholds (warnings only).",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Maximum new inference requests to execute in this invocation.",
    )
    parser.add_argument(
        "--max-runtime-seconds",
        type=float,
        default=None,
        help="Maximum elapsed wall-clock budget (seconds) for this invocation.",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=settings.inference.ollama_base_url,
        help="Local Ollama HTTP base URL.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=settings.inference.max_retries,
        help="Maximum retries for transient connection/server errors.",
    )
    parser.add_argument(
        "--allow-docker-sandbox",
        action="store_true",
        help="Allow executing coding tasks inside an isolated Docker container if available.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity.",
    )
    return parser


def _resolve_resume_dir(resume_arg: str, output_dir: Path) -> Path:
    candidate = Path(resume_arg)
    if candidate.exists() and (candidate / "config.json").exists():
        return candidate
    return output_dir / resume_arg


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    resume_dir: Optional[Path] = None
    if args.resume:
        resume_dir = _resolve_resume_dir(args.resume, args.output_dir)
        cfg_file = resume_dir / "config.json"
        if not cfg_file.exists():
            parser.error(f"Resume config not found: {cfg_file}")
        saved_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        # If user didn't pass --models on resume, inherit saved config fields unless overridden
        models = args.models if args.models else saved_cfg["models"]
        dataset_path = (
            args.dataset
            if args.dataset != get_settings().default_dataset_path
            else Path(saved_cfg["dataset_path"])
        )
        limit = args.limit if args.limit is not None else saved_cfg.get("selected_items_count")
        if limit == saved_cfg.get("total_dataset_items"):
            limit = None
    else:
        if not args.models:
            parser.error("--models is required unless --resume is specified.")
        models = args.models
        dataset_path = args.dataset
        limit = args.limit

    think_flag: Optional[bool]
    if args.think == "on":
        think_flag = True
    elif args.think == "off":
        think_flag = False
    else:
        think_flag = None

    safety_policy = ResourceSafetyPolicy(
        min_available_ram_mb=args.min_available_ram_mb,
        min_available_ram_loaded_mb=args.min_available_ram_loaded_mb,
        max_ram_percent=args.max_ram_percent,
        critical_ram_percent=args.critical_ram_percent,
        safety_margin_mb=args.safety_margin_mb,
        abort_on_critical_pressure=not args.disable_memory_guard,
    )

    exclude_item_ids: list[str] = []
    for ref in args.exclude_experiments:
        ref_dir = _resolve_resume_dir(ref, args.output_dir)
        cfg_file = ref_dir / "config.json"
        if not cfg_file.exists():
            parser.error(f"Exclude experiment config not found: {cfg_file}")
        ref_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        # Validate configuration compatibility before excluding items
        if (
            list(ref_cfg.get("models") or []) != list(models)
            or ref_cfg.get("mode") != args.mode
            or int(ref_cfg.get("num_ctx", -1)) != args.num_ctx
            or float(ref_cfg.get("temperature", -1.0)) != args.temperature
            or bool(ref_cfg.get("stream", False)) != args.stream
        ):
            parser.error(
                f"Experiment {ref} is incompatible with current model/generation settings and cannot be merged."
            )
        rec_file = ref_dir / "records.jsonl"
        if rec_file.exists():
            by_item: dict[str, set[str]] = {}
            for line in rec_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("inference_success"):
                    by_item.setdefault(row["item_id"], set()).add(row["model"])
            req_models = set(models)
            for item_id, done_models in by_item.items():
                if req_models.issubset(done_models):
                    exclude_item_ids.append(item_id)

    run_config = BenchmarkRunConfig(
        models=models,
        dataset_path=dataset_path,
        limit=limit,
        sample_strategy=args.sample_strategy,
        seed=args.seed,
        repetitions=args.repetitions,
        num_ctx=args.num_ctx,
        max_tokens_override=args.max_tokens,
        temperature=args.temperature,
        connect_timeout_s=args.connect_timeout,
        timeout_s=args.timeout,
        mode=args.mode,
        stream=args.stream,
        think=think_flag,
        output_dir=args.output_dir,
        allow_docker_sandbox=args.allow_docker_sandbox,
        randomize_order=args.randomize_order,
        safety_policy=safety_policy,
        max_requests=args.max_requests,
        max_runtime_seconds=args.max_runtime_seconds,
        retry_failed=args.retry_failed,
        exclude_item_ids=sorted(set(exclude_item_ids)),
    )

    profiler = HardwareProfiler()
    with OllamaInferenceEngine(
        base_url=args.ollama_url,
        connect_timeout_s=args.connect_timeout,
        inference_timeout_s=args.timeout,
        max_retries=args.max_retries,
    ) as engine:
        runner = BenchmarkRunner(engine=engine, profiler=profiler)
        result = runner.run(run_config, resume_experiment_dir=resume_dir)

    output_summary = {
        "experiment_id": result["experiment_id"],
        "status": result["status"],
        "interrupted_reason": result["interrupted_reason"],
        "output_dir": result["output_dir"],
        "artifacts": result["paths"],
        "groups": [
            {
                "model": g["model"],
                "execution_mode": g["execution_mode"],
                **g["overall"],
            }
            for g in result["summary"]["groups"]
        ],
    }
    print(json.dumps(output_summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
