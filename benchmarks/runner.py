"""Resumable, resource-aware benchmark runner for RouteMind."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import signal
import subprocess
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.evaluation.dataset import BenchmarkItem, load_any_benchmark_items
from backend.evaluation.evaluator import EvaluationResult, evaluate_response
from backend.inference.base import BaseInferenceEngine, GenerationConfig, InferenceRequest
from backend.inference.exceptions import InferenceError
from backend.monitoring.hardware_profiler import HardwareProfiler
from backend.monitoring.resource_guard import ResourceGuard, ResourceSafetyPolicy
from benchmarks.reporting import (
    BenchmarkRecord,
    build_experiment_summary,
    write_experiment_artifacts,
)

logger = logging.getLogger(__name__)

ExecutionModeChoice = Literal["warm", "cold", "both"]
SampleStrategy = Literal["stratified", "random", "sequential"]
RunStatus = Literal[
    "running",
    "completed",
    "interrupted_resource_guard",
    "interrupted_budget",
    "interrupted_signal",
]


class BenchmarkRunConfig(BaseModel):
    """Configuration for a reproducible, resumable RouteMind benchmark experiment."""

    models: list[str] = Field(min_length=1)
    dataset_path: Path
    limit: Optional[int] = Field(default=None, ge=1)
    sample_strategy: SampleStrategy = "stratified"
    seed: int = 42
    repetitions: int = Field(default=1, ge=1)
    num_ctx: int = Field(default=2048, ge=128)
    max_tokens_override: Optional[int] = Field(default=None, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    connect_timeout_s: float = Field(default=10.0, gt=0.0)
    timeout_s: float = Field(default=120.0, gt=0.0)
    mode: ExecutionModeChoice = "warm"
    stream: bool = False
    think: Optional[bool] = None
    output_dir: Path = Path("results")
    allow_docker_sandbox: bool = False
    randomize_order: bool = False
    safety_policy: ResourceSafetyPolicy = Field(default_factory=ResourceSafetyPolicy)
    max_requests: Optional[int] = Field(default=None, ge=1)
    max_runtime_seconds: Optional[float] = Field(default=None, gt=0.0)
    retry_failed: bool = False
    exclude_item_ids: list[str] = Field(default_factory=list)


class CheckpointState(BaseModel):
    """Atomic checkpoint persisted after every completed/failed request."""

    experiment_id: str
    config_hash: str
    status: RunStatus = "running"
    interrupted_reason: Optional[str] = None
    completed_keys: list[str] = Field(default_factory=list)
    failed_keys: list[str] = Field(default_factory=list)
    total_planned_pairs: int
    updated_at_utc: str


def make_pair_key(model: str, exec_mode: str, rep: int, item_id: str) -> str:
    return f"{model}|{exec_mode}|{rep}|{item_id}"


def compute_config_hash(
    models: list[str],
    dataset_path: str | Path,
    selected_item_ids: list[str],
    mode: str,
    repetitions: int,
    num_ctx: int,
    max_tokens_override: Optional[int],
    temperature: float,
    seed: int,
    stream: bool,
    think: Optional[bool],
    allow_docker_sandbox: bool,
) -> str:
    """Compute canonical configuration digest to prevent inconsistent resume merges."""
    canonical = {
        "models": list(models),
        "dataset_name": Path(dataset_path).name,
        "selected_item_ids": list(selected_item_ids),
        "mode": mode,
        "repetitions": repetitions,
        "num_ctx": num_ctx,
        "max_tokens_override": max_tokens_override,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
        "think": think,
        "allow_docker_sandbox": allow_docker_sandbox,
    }
    blob = json.dumps(canonical, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def select_benchmark_items(
    items: list[BenchmarkItem],
    limit: Optional[int],
    seed: int,
    strategy: SampleStrategy = "stratified",
) -> list[BenchmarkItem]:
    """Deterministically select benchmark items without mutating input list."""
    if limit is None or limit >= len(items):
        return list(items)

    rng = random.Random(seed)
    if strategy == "sequential":
        return list(items[:limit])
    if strategy == "random":
        pool = list(items)
        rng.shuffle(pool)
        return pool[:limit]

    buckets: dict[str, list[BenchmarkItem]] = defaultdict(list)
    for item in items:
        cat_key = str(
            item.verification_spec.get("_phase2_task_category") or item.category
        )
        buckets[cat_key].append(item)
    for cat in sorted(buckets.keys()):
        rng.shuffle(buckets[cat])

    selected: list[BenchmarkItem] = []
    ordered_cats = sorted(buckets.keys())
    idx = 0
    while len(selected) < limit:
        progressed = False
        for cat in ordered_cats:
            if idx < len(buckets[cat]):
                selected.append(buckets[cat][idx])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _try_git_commit() -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            val = proc.stdout.strip()
            return val or None
    except OSError:
        pass
    return None


def generate_experiment_id(now_utc: Optional[datetime] = None) -> str:
    """Create a collision-resistant experiment directory identifier."""
    dt = now_utc or datetime.now(timezone.utc)
    stamp = dt.strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"exp_{stamp}_{suffix}"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _append_record_jsonl(path: Path, record: BenchmarkRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load_existing_records(jsonl_path: Path) -> list[BenchmarkRecord]:
    records: list[BenchmarkRecord] = []
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(BenchmarkRecord.model_validate_json(stripped))
    return records


class BenchmarkRunner:
    """Executes resumable, resource-guarded benchmark evaluations across local models."""

    def __init__(
        self,
        engine: BaseInferenceEngine,
        profiler: HardwareProfiler,
    ) -> None:
        self._engine = engine
        self._profiler = profiler

    def _resolve_model_metadata(self, models: list[str]) -> dict[str, dict[str, Any]]:
        metadata: dict[str, dict[str, Any]] = {}
        try:
            installed = self._engine.list_models()
        except InferenceError as exc:
            logger.warning("Could not query model metadata: %s", exc)
            return metadata

        for model_name in models:
            info = self._engine.get_model_info(model_name)
            if info is None:
                for cand in installed:
                    if cand.name == model_name:
                        info = cand
                        break
            if info is not None:
                metadata[model_name] = info.model_dump()
        return metadata

    def _safe_unload(self, model_name: str) -> None:
        try:
            self._engine.unload_model(model_name)
            self._profiler.invalidate_pid_cache()
        except InferenceError as exc:
            logger.debug("Unload skipped/failed for %s: %s", model_name, exc)

    def run(
        self,
        config: BenchmarkRunConfig,
        resume_experiment_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        run_start_monotonic = time.monotonic()
        guard = ResourceGuard(config.safety_policy)

        all_items = load_any_benchmark_items(config.dataset_path)
        if config.exclude_item_ids and resume_experiment_dir is None:
            excl = set(config.exclude_item_ids)
            all_items = [it for it in all_items if it.id not in excl]
        selected_items = select_benchmark_items(
            all_items,
            limit=config.limit,
            seed=config.seed,
            strategy=config.sample_strategy,
        )
        selected_ids = [i.id for i in selected_items]
        modes_to_run = ["warm", "cold"] if config.mode == "both" else [config.mode]
        total_planned_pairs = (
            len(config.models) * len(modes_to_run) * config.repetitions * len(selected_items)
        )

        # Resume vs Fresh initialization
        records_by_key: dict[str, BenchmarkRecord] = {}
        warmup_metadata: dict[str, Any] = {}
        if resume_experiment_dir is not None:
            exp_dir = Path(resume_experiment_dir)
            cfg_path = exp_dir / "config.json"
            ckpt_path = exp_dir / "checkpoint.json"
            jsonl_path = exp_dir / "records.jsonl"
            if not cfg_path.exists():
                raise FileNotFoundError(
                    f"Cannot resume: missing config.json in {exp_dir}"
                )
            saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            experiment_id = str(saved_cfg["experiment_id"])
            saved_ids = list(saved_cfg.get("selected_item_ids") or [])
            saved_hash = saved_cfg.get("config_hash") or compute_config_hash(
                models=saved_cfg["models"],
                dataset_path=saved_cfg["dataset_path"],
                selected_item_ids=saved_ids,
                mode=saved_cfg["mode"],
                repetitions=saved_cfg["repetitions"],
                num_ctx=saved_cfg["num_ctx"],
                max_tokens_override=saved_cfg.get("max_tokens_override"),
                temperature=saved_cfg["temperature"],
                seed=saved_cfg["seed"],
                stream=saved_cfg["stream"],
                think=saved_cfg.get("think"),
                allow_docker_sandbox=saved_cfg.get("allow_docker_sandbox", False),
            )
            incoming_hash = compute_config_hash(
                models=config.models,
                dataset_path=config.dataset_path,
                selected_item_ids=selected_ids,
                mode=config.mode,
                repetitions=config.repetitions,
                num_ctx=config.num_ctx,
                max_tokens_override=config.max_tokens_override,
                temperature=config.temperature,
                seed=config.seed,
                stream=config.stream,
                think=config.think,
                allow_docker_sandbox=config.allow_docker_sandbox,
            )
            if saved_hash != incoming_hash:
                raise ValueError(
                    f"Incompatible resume configuration for '{experiment_id}': "
                    f"saved hash {saved_hash} != requested hash {incoming_hash}"
                )

            existing_records = _load_existing_records(jsonl_path)
            for rec in existing_records:
                k = make_pair_key(rec.model, rec.execution_mode, rec.repetition, rec.item_id)
                records_by_key[k] = rec
            if config.retry_failed:
                # Drop previously failed records so they can be retried cleanly without duplicates
                records_by_key = {
                    k: r for k, r in records_by_key.items() if r.inference_success
                }
                # Rewrite deduplicated base JSONL atomically before appending retries
                tmp_jsonl = exp_dir / "records.jsonl.tmp"
                with tmp_jsonl.open("w", encoding="utf-8") as h:
                    for r in records_by_key.values():
                        h.write(r.model_dump_json() + "\n")
                os.replace(tmp_jsonl, jsonl_path)

            warmup_metadata = dict(saved_cfg.get("warmup") or {})
            now_utc = datetime.fromisoformat(saved_cfg["timestamp_utc"])
            config_hash = saved_hash
            logger.info(
                "Resuming experiment=%s with %d preserved records (%d total planned)",
                experiment_id,
                len(records_by_key),
                total_planned_pairs,
            )
        else:
            now_utc = datetime.now(timezone.utc)
            experiment_id = generate_experiment_id(now_utc)
            exp_dir = config.output_dir / experiment_id
            exp_dir.mkdir(parents=True, exist_ok=True)
            config_hash = compute_config_hash(
                models=config.models,
                dataset_path=config.dataset_path,
                selected_item_ids=selected_ids,
                mode=config.mode,
                repetitions=config.repetitions,
                num_ctx=config.num_ctx,
                max_tokens_override=config.max_tokens_override,
                temperature=config.temperature,
                seed=config.seed,
                stream=config.stream,
                think=config.think,
                allow_docker_sandbox=config.allow_docker_sandbox,
            )

        jsonl_path = exp_dir / "records.jsonl"
        ckpt_path = exp_dir / "checkpoint.json"
        dataset_versions = sorted({item.dataset_version for item in selected_items})
        runtime_version = self._engine.get_runtime_version()
        hardware_info = self._profiler.get_hardware_info()
        model_metadata = self._resolve_model_metadata(config.models)

        def _build_config_meta(status: RunStatus, reason: Optional[str]) -> dict[str, Any]:
            return {
                "experiment_id": experiment_id,
                "config_hash": config_hash,
                "status": status,
                "interrupted_reason": reason,
                "timestamp_utc": now_utc.isoformat(),
                "last_updated_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": _try_git_commit(),
                "python_version": platform.python_version(),
                "runtime": self._engine.runtime_name,
                "runtime_version": runtime_version,
                "dataset_path": str(config.dataset_path),
                "dataset_version": ", ".join(dataset_versions),
                "total_dataset_items": len(all_items),
                "selected_items_count": len(selected_items),
                "selected_item_ids": selected_ids,
                "sample_strategy": config.sample_strategy,
                "models": config.models,
                "model_metadata": model_metadata,
                "mode": config.mode,
                "repetitions": config.repetitions,
                "seed": config.seed,
                "num_ctx": config.num_ctx,
                "max_tokens_override": config.max_tokens_override,
                "temperature": config.temperature,
                "connect_timeout_s": config.connect_timeout_s,
                "timeout_s": config.timeout_s,
                "stream": config.stream,
                "think": config.think,
                "allow_docker_sandbox": config.allow_docker_sandbox,
                "randomize_order": config.randomize_order,
                "safety_policy": config.safety_policy.model_dump(),
                "max_requests": config.max_requests,
                "max_runtime_seconds": config.max_runtime_seconds,
                "warmup": warmup_metadata,
            }

        def _save_checkpoint(status: RunStatus, reason: Optional[str]) -> None:
            completed = [
                k for k, r in records_by_key.items() if r.inference_success
            ]
            failed = [
                k for k, r in records_by_key.items() if not r.inference_success
            ]
            ckpt = CheckpointState(
                experiment_id=experiment_id,
                config_hash=config_hash,
                status=status,
                interrupted_reason=reason,
                completed_keys=completed,
                failed_keys=failed,
                total_planned_pairs=total_planned_pairs,
                updated_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            _atomic_write_json(ckpt_path, ckpt.model_dump())

        # Persist initial config & checkpoint immediately so interrupted runs are always resumable
        _atomic_write_json(exp_dir / "config.json", _build_config_meta("running", None))
        _save_checkpoint("running", None)

        # Install graceful SIGINT/SIGTERM handler only on main thread
        signal_interrupted = {"flag": False, "sig": None}
        prev_sigint = None
        try:
            def _handle_signal(signum: int, _frame: Any) -> None:
                signal_interrupted["flag"] = True
                signal_interrupted["sig"] = signum
                self._engine.cancel_active_request()

            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handle_signal)
        except ValueError:
            # Not on main thread (e.g., inside pytest worker thread)
            prev_sigint = None

        run_status: RunStatus = "completed"
        interrupted_reason: Optional[str] = None
        new_requests_executed = 0

        # Deterministic model ordering (optionally randomized by seed)
        ordered_models = list(config.models)
        if config.randomize_order:
            random.Random(config.seed).shuffle(ordered_models)

        try:
            for model_name in ordered_models:
                if run_status != "completed":
                    break

                model_available: Optional[bool] = None
                try:
                    model_available = self._engine.is_model_available(model_name)
                except InferenceError as exc:
                    logger.warning(
                        "Could not verify model availability for %s: %s", model_name, exc
                    )

                model_size_bytes = (model_metadata.get(model_name) or {}).get("size_bytes")
                guard.reset_pressure_counter()

                for exec_mode in modes_to_run:
                    if run_status != "completed":
                        break

                    # Check if any work remains for this (model, exec_mode) before loading
                    remaining_work_exists = any(
                        make_pair_key(model_name, exec_mode, rep, item.id)
                        not in records_by_key
                        for rep in range(1, config.repetitions + 1)
                        for item in selected_items
                    )
                    if not remaining_work_exists:
                        logger.info(
                            "Skipping already-completed model=%s mode=%s",
                            model_name,
                            exec_mode,
                        )
                        continue

                    logger.info(
                        "Starting model=%s mode=%s items=%d reps=%d",
                        model_name,
                        exec_mode,
                        len(selected_items),
                        config.repetitions,
                    )

                    if exec_mode == "warm" and model_available is True:
                        pre_snap = self._profiler.take_snapshot(allow_pid_refresh=False)
                        pre_load_check = guard.check_pre_inference(
                            pre_snap,
                            expected_model_size_bytes=model_size_bytes,
                            model_already_loaded=False,
                        )
                        if not pre_load_check.allowed:
                            run_status = "interrupted_resource_guard"
                            interrupted_reason = pre_load_check.reason
                            logger.error("Resource guard blocked load of %s: %s", model_name, interrupted_reason)
                            break

                        try:
                            warmup_info = self._engine.load_model(
                                model_name=model_name,
                                num_ctx=config.num_ctx,
                                keep_alive="5m",
                            )
                            warmup_metadata[f"{model_name}:{exec_mode}"] = warmup_info
                            self._profiler.invalidate_pid_cache()
                        except InferenceError as exc:
                            logger.warning(
                                "Warmup load failed for model=%s: %s", model_name, exc
                            )
                            warmup_metadata[f"{model_name}:{exec_mode}"] = {"error": str(exc)}

                    for rep in range(1, config.repetitions + 1):
                        if run_status != "completed":
                            break

                        items_for_rep = list(selected_items)
                        if config.randomize_order:
                            random.Random(config.seed + rep).shuffle(items_for_rep)

                        for item in items_for_rep:
                            pair_key = make_pair_key(model_name, exec_mode, rep, item.id)
                            if pair_key in records_by_key:
                                continue

                            if signal_interrupted["flag"]:
                                run_status = "interrupted_signal"
                                interrupted_reason = f"Received interrupt signal {signal_interrupted['sig']}"
                                break
                            if (
                                config.max_requests is not None
                                and new_requests_executed >= config.max_requests
                            ):
                                run_status = "interrupted_budget"
                                interrupted_reason = (
                                    f"Reached --max-requests budget ({config.max_requests})"
                                )
                                break
                            if (
                                config.max_runtime_seconds is not None
                                and (time.monotonic() - run_start_monotonic)
                                >= config.max_runtime_seconds
                            ):
                                run_status = "interrupted_budget"
                                interrupted_reason = (
                                    f"Reached --max-runtime-seconds budget ({config.max_runtime_seconds}s)"
                                )
                                break

                            # Pre-inference memory check
                            pre_snap = self._profiler.take_snapshot(allow_pid_refresh=False)
                            is_loaded_now = (exec_mode == "warm")
                            pre_check = guard.check_pre_inference(
                                pre_snap,
                                expected_model_size_bytes=model_size_bytes,
                                model_already_loaded=is_loaded_now,
                            )
                            if not pre_check.allowed:
                                run_status = "interrupted_resource_guard"
                                interrupted_reason = pre_check.reason
                                logger.error(
                                    "Resource guard halted benchmark before %s: %s",
                                    pair_key,
                                    interrupted_reason,
                                )
                                break

                            if exec_mode == "cold":
                                self._safe_unload(model_name)

                            max_tokens = (
                                config.max_tokens_override
                                if config.max_tokens_override is not None
                                else item.max_tokens
                            )
                            req = InferenceRequest(
                                model=model_name,
                                prompt=item.prompt,
                                stream=config.stream,
                                generation=GenerationConfig(
                                    num_ctx=config.num_ctx,
                                    num_predict=max_tokens,
                                    temperature=config.temperature,
                                    seed=config.seed,
                                    keep_alive=0 if exec_mode == "cold" else "5m",
                                    think=config.think,
                                ),
                            )

                            with self._profiler.monitor_session() as monitor:
                                response = self._engine.generate(req)

                            new_requests_executed += 1
                            if exec_mode == "cold":
                                self._profiler.invalidate_pid_cache()

                            evaluation: Optional[EvaluationResult] = None
                            if response.success:
                                evaluation = evaluate_response(
                                    item=item,
                                    response_text=response.text,
                                    allow_docker_sandbox=config.allow_docker_sandbox,
                                )

                            post_check_status = pre_check.status
                            if monitor.summary is not None:
                                post_check = guard.evaluate_post_inference(monitor.summary)
                                post_check_status = post_check.status
                            else:
                                post_check = None

                            task_cat_orig = str(
                                item.verification_spec.get("_phase2_task_category")
                                or item.category
                            )
                            item_split = item.verification_spec.get("_phase2_split")
                            rec = BenchmarkRecord.from_components(
                                experiment_id=experiment_id,
                                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                                execution_mode=exec_mode,
                                repetition=rep,
                                item_id=item.id,
                                category=item.category,
                                task_category=task_cat_orig,
                                split=str(item_split) if item_split else None,
                                difficulty=item.difficulty,
                                dataset_version=item.dataset_version,
                                evaluation_method=item.evaluation_method,
                                prompt=item.prompt,
                                response=response,
                                evaluation=evaluation,
                                hardware=monitor.summary,
                                model_digest=(model_metadata.get(model_name) or {}).get("digest"),
                                guard_status=post_check_status,
                            )
                            records_by_key[pair_key] = rec
                            _append_record_jsonl(jsonl_path, rec)
                            _save_checkpoint("running", None)

                            if post_check is not None and not post_check.allowed:
                                run_status = "interrupted_resource_guard"
                                interrupted_reason = post_check.reason
                                logger.error(
                                    "Post-inference resource guard triggered after %s: %s",
                                    pair_key,
                                    interrupted_reason,
                                )
                                break

                    if model_available is True:
                        self._safe_unload(model_name)
        finally:
            if prev_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                except ValueError:
                    pass

        all_records = list(records_by_key.values())
        final_config_meta = _build_config_meta(run_status, interrupted_reason)
        _save_checkpoint(run_status, interrupted_reason)
        summary = build_experiment_summary(
            experiment_id=experiment_id,
            records=all_records,
            hardware_info=hardware_info,
            config_metadata=final_config_meta,
        )
        paths = write_experiment_artifacts(
            output_dir=exp_dir,
            records=all_records,
            config_metadata=final_config_meta,
            summary=summary,
            write_jsonl=False,  # Already persisted incrementally
        )
        # Ensure records.jsonl exists even if 0 requests ran before guard halt
        if not jsonl_path.exists():
            jsonl_path.touch()

        return {
            "experiment_id": experiment_id,
            "status": run_status,
            "interrupted_reason": interrupted_reason,
            "output_dir": str(exp_dir),
            "paths": {k: str(v) for k, v in paths.items()},
            "summary": summary,
        }
