"""Model performance label generation and Pareto-aware routing target construction."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.datasets.schema import DatasetSample, load_dataset_samples
from benchmarks.reporting import BenchmarkRecord


class ModelPerformanceLabel(BaseModel):
    """Observed per-(sample, model) performance label derived strictly from real inference."""

    sample_id: str
    model_id: str
    model_digest: Optional[str] = None
    split: str
    response_status: str  # "completed", "timeout", "failed", "interrupted"
    evaluation_status: str  # "correct", "incorrect", "unevaluated", "not_run"
    correctness_score: Optional[float] = None  # 1.0, 0.0, or None when unevaluated/not_run
    task_success: Optional[bool] = None
    inference_latency_ms: Optional[float] = None
    time_to_first_token_ms: Optional[float] = None
    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None
    model_load_duration_ms: Optional[float] = None
    sampled_peak_ram_mb: Optional[float] = None
    sampled_peak_process_tree_private_mb: Optional[float] = None
    sampled_peak_process_tree_rss_mb: Optional[float] = None
    sampled_peak_ram_delta_mb: Optional[float] = None
    memory_before_inference_mb: Optional[float] = None
    available_ram_mb: Optional[float] = None
    cpu_utilization: Optional[float] = None
    is_cold_start: Optional[bool] = None
    done_reason: Optional[str] = None
    runtime_configuration: dict[str, Any] = Field(default_factory=dict)
    experiment_id: str
    repetition_id: int


RoutingTargetStatus = Literal[
    "routable",
    "abstain_none_correct",
    "abstain_insufficient_evidence",
]


class RoutingTargetRecord(BaseModel):
    """Multi-objective routing targets derived strictly from comparable observed candidates.

    Note: Target fields (`fastest_correct_model`, `pareto_frontier_candidates`, etc.) are
    training/evaluation targets ONLY and must NEVER be used as router input features.
    """

    sample_id: str
    split: str
    task_category: str
    target_status: RoutingTargetStatus
    candidate_models_observed: list[str]
    feasible_candidates: list[str]
    correct_candidates: list[str]
    feasible_correct_candidates: list[str]
    pareto_frontier_candidates: list[str]
    fastest_correct_model: Optional[str] = None
    lowest_resource_correct_model: Optional[str] = None
    quality_first_candidate: Optional[str] = None
    latency_first_candidate: Optional[str] = None
    no_correct_model: bool
    insufficient_evidence: bool
    memory_budget_mb: Optional[float] = None
    per_model_observations: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _derive_response_status(rec: BenchmarkRecord) -> str:
    if rec.inference_success:
        return "completed"
    if rec.error_type == "InferenceTimeoutError":
        return "timeout"
    if rec.error_type == "InferenceCancelledError":
        return "interrupted"
    return "failed"


def build_model_performance_labels(
    records: list[BenchmarkRecord],
    configs_by_exp: dict[str, dict[str, Any]],
    samples_by_id: Optional[dict[str, DatasetSample]] = None,
) -> list[ModelPerformanceLabel]:
    """Convert raw BenchmarkRecords into clean ModelPerformanceLabel entries."""
    labels: list[ModelPerformanceLabel] = []
    for rec in records:
        cfg = configs_by_exp.get(rec.experiment_id) or {}
        model_meta = (cfg.get("model_metadata") or {}).get(rec.model) or {}
        digest = rec.model_digest or model_meta.get("digest")

        sample = samples_by_id.get(rec.item_id) if samples_by_id else None
        split_val = rec.split or (sample.split if sample else "unknown")

        resp_status = _derive_response_status(rec)
        if rec.evaluation_status == "correct":
            corr_score: Optional[float] = 1.0
            task_succ: Optional[bool] = True
        elif rec.evaluation_status == "incorrect":
            corr_score = 0.0
            task_succ = False
        elif rec.evaluation_status == "unevaluated":
            corr_score = None
            task_succ = None
        else:
            # Failed/not_run inference: task did not succeed, correctness is 0.0 or None?
            # Keep correctness_score=None when evaluation didn't run, task_success=False on failure
            corr_score = None
            task_succ = False if not rec.inference_success else None

        runtime_cfg = {
            "runtime": rec.runtime,
            "runtime_version": rec.runtime_version,
            "execution_mode": rec.execution_mode,
            "num_ctx": cfg.get("num_ctx"),
            "temperature": cfg.get("temperature"),
            "max_tokens_override": cfg.get("max_tokens_override"),
            "stream": cfg.get("stream"),
            "think": cfg.get("think"),
        }

        labels.append(
            ModelPerformanceLabel(
                sample_id=rec.item_id,
                model_id=rec.model,
                model_digest=digest,
                split=split_val,
                response_status=resp_status,
                evaluation_status=rec.evaluation_status,
                correctness_score=corr_score,
                task_success=task_succ,
                inference_latency_ms=(
                    rec.end_to_end_latency_ms if rec.inference_success else None
                ),
                time_to_first_token_ms=rec.time_to_first_token_ms,
                prompt_tokens=rec.prompt_eval_count,
                output_tokens=rec.eval_count,
                tokens_per_second=rec.tokens_per_second,
                model_load_duration_ms=rec.load_duration_ms,
                sampled_peak_ram_mb=rec.sampled_peak_ram_used_mb,
                sampled_peak_process_tree_private_mb=rec.sampled_peak_process_tree_private_mb,
                sampled_peak_process_tree_rss_mb=rec.sampled_peak_process_tree_rss_mb,
                sampled_peak_ram_delta_mb=rec.sampled_peak_ram_delta_mb,
                memory_before_inference_mb=rec.memory_before_ram_used_mb,
                available_ram_mb=rec.memory_before_ram_available_mb,
                cpu_utilization=rec.sampled_peak_cpu_percent,
                is_cold_start=rec.is_cold_start,
                done_reason=rec.done_reason,
                runtime_configuration=runtime_cfg,
                experiment_id=rec.experiment_id,
                repetition_id=rec.repetition,
            )
        )
    return labels


def _is_pareto_dominated(
    cand_a: dict[str, Any], cand_b: dict[str, Any]
) -> bool:
    """Return True if cand_b strictly dominates cand_a on (error_rate, latency, ram).

    Lower error_rate (1 - correctness), lower latency, and lower RAM are better.
    """
    err_a = 1.0 - float(cand_a["correctness_score"])
    err_b = 1.0 - float(cand_b["correctness_score"])
    lat_a = cand_a["latency_ms"]
    lat_b = cand_b["latency_ms"]
    ram_a = cand_a["resource_mb"]
    ram_b = cand_b["resource_mb"]

    if lat_a is None or lat_b is None:
        return False

    objs_a = [err_a, float(lat_a)]
    objs_b = [err_b, float(lat_b)]
    if ram_a is not None and ram_b is not None:
        objs_a.append(float(ram_a))
        objs_b.append(float(ram_b))

    no_worse = all(b <= a for a, b in zip(objs_a, objs_b))
    strictly_better = any(b < a for a, b in zip(objs_a, objs_b))
    return no_worse and strictly_better


def compute_pareto_frontier(candidates: list[dict[str, Any]]) -> list[str]:
    """Identify non-dominated model IDs across observed quality, latency, and resource cost."""
    evaluable = [
        c
        for c in candidates
        if c.get("correctness_score") is not None and c.get("latency_ms") is not None
    ]
    frontier: list[str] = []
    for cand in evaluable:
        dominated = any(
            other["model_id"] != cand["model_id"] and _is_pareto_dominated(cand, other)
            for other in evaluable
        )
        if not dominated:
            frontier.append(cand["model_id"])
    return sorted(frontier)


def _aggregate_model_obs(obs_list: list[ModelPerformanceLabel]) -> dict[str, Any]:
    """Aggregate repeated observations for a single (sample_id, model_id) pair."""
    evaluable_scores = [o.correctness_score for o in obs_list if o.correctness_score is not None]
    latencies = [o.inference_latency_ms for o in obs_list if o.inference_latency_ms is not None]
    priv_rams = [
        o.sampled_peak_process_tree_private_mb
        for o in obs_list
        if o.sampled_peak_process_tree_private_mb is not None
    ]
    rams = [o.sampled_peak_ram_mb for o in obs_list if o.sampled_peak_ram_mb is not None]
    avail_rams = [o.available_ram_mb for o in obs_list if o.available_ram_mb is not None]

    mean_score = sum(evaluable_scores) / len(evaluable_scores) if evaluable_scores else None
    mean_lat = sum(latencies) / len(latencies) if latencies else None
    mean_priv_ram = sum(priv_rams) / len(priv_rams) if priv_rams else None
    mean_ram = sum(rams) / len(rams) if rams else None
    min_avail = min(avail_rams) if avail_rams else None
    any_completed = any(o.response_status == "completed" for o in obs_list)

    return {
        "observation_count": len(obs_list),
        "completed": any_completed,
        "correctness_score": mean_score,
        "is_correct": (mean_score is not None and mean_score >= 0.5),
        "latency_ms": mean_lat,
        "process_tree_private_mb": mean_priv_ram,
        "sampled_peak_ram_mb": mean_ram,
        "resource_mb": mean_priv_ram if mean_priv_ram is not None else mean_ram,
        "min_available_ram_mb": min_avail,
    }


def build_routing_targets(
    labels: list[ModelPerformanceLabel],
    candidate_models: list[str],
    samples_by_id: Optional[dict[str, DatasetSample]] = None,
    min_available_ram_mb: Optional[float] = None,
    max_sampled_ram_mb: Optional[float] = None,
) -> list[RoutingTargetRecord]:
    """Construct multi-objective routing targets without forcing invalid labels."""
    by_sample_model: dict[str, dict[str, list[ModelPerformanceLabel]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for lbl in labels:
        by_sample_model[lbl.sample_id][lbl.model_id].append(lbl)

    targets: list[RoutingTargetRecord] = []
    for sample_id in sorted(by_sample_model.keys()):
        model_map = by_sample_model[sample_id]
        observed_models = sorted(model_map.keys())
        sample_obj = samples_by_id.get(sample_id) if samples_by_id else None
        split_val = (
            sample_obj.split
            if sample_obj
            else next(iter(model_map.values()))[0].split
        )
        task_cat = sample_obj.task_category if sample_obj else "unknown"

        per_model_obs: dict[str, dict[str, Any]] = {}
        feasible_candidates: list[str] = []
        correct_candidates: list[str] = []
        feasible_correct: list[str] = []
        pareto_input: list[dict[str, Any]] = []

        for m in observed_models:
            agg = _aggregate_model_obs(model_map[m])
            feasible = agg["completed"]
            if feasible and min_available_ram_mb is not None and agg["min_available_ram_mb"] is not None:
                if agg["min_available_ram_mb"] < min_available_ram_mb:
                    feasible = False
            if feasible and max_sampled_ram_mb is not None and agg["resource_mb"] is not None:
                if agg["resource_mb"] > max_sampled_ram_mb:
                    feasible = False

            agg["feasible"] = feasible
            per_model_obs[m] = agg
            if feasible:
                feasible_candidates.append(m)
            if agg["is_correct"]:
                correct_candidates.append(m)
            if feasible and agg["is_correct"]:
                feasible_correct.append(m)
            pareto_input.append({"model_id": m, **agg})

        # Check whether all candidate_models have comparable evaluable observations
        has_all_candidates = all(
            m in per_model_obs and per_model_obs[m]["correctness_score"] is not None
            for m in candidate_models
        )
        insufficient_evidence = not has_all_candidates or len(observed_models) < len(candidate_models)
        no_correct = len(feasible_correct) == 0

        pareto_frontier = compute_pareto_frontier(
            [c for c in pareto_input if c["model_id"] in feasible_candidates]
        )

        fastest_correct: Optional[str] = None
        lowest_res_correct: Optional[str] = None
        if feasible_correct:
            with_lat = [
                (m, per_model_obs[m]["latency_ms"])
                for m in feasible_correct
                if per_model_obs[m]["latency_ms"] is not None
            ]
            if with_lat:
                fastest_correct = min(with_lat, key=lambda x: x[1])[0]
            with_res = [
                (m, per_model_obs[m]["resource_mb"])
                for m in feasible_correct
                if per_model_obs[m]["resource_mb"] is not None
            ]
            if with_res:
                lowest_res_correct = min(with_res, key=lambda x: x[1])[0]

        quality_first: Optional[str] = None
        latency_first: Optional[str] = None
        if feasible_candidates:
            # Quality-first: highest correctness_score, tie-break by lowest latency
            qual_cands = [
                (
                    m,
                    -(per_model_obs[m]["correctness_score"] or -1.0),
                    per_model_obs[m]["latency_ms"] or float("inf"),
                )
                for m in feasible_candidates
                if per_model_obs[m]["correctness_score"] is not None
            ]
            if qual_cands:
                quality_first = min(qual_cands, key=lambda x: (x[1], x[2]))[0]

            lat_cands = [
                (m, per_model_obs[m]["latency_ms"])
                for m in feasible_candidates
                if per_model_obs[m]["latency_ms"] is not None
            ]
            if lat_cands:
                latency_first = min(lat_cands, key=lambda x: x[1])[0]

        if insufficient_evidence:
            status: RoutingTargetStatus = "abstain_insufficient_evidence"
        elif no_correct:
            status = "abstain_none_correct"
        else:
            status = "routable"

        targets.append(
            RoutingTargetRecord(
                sample_id=sample_id,
                split=split_val,
                task_category=task_cat,
                target_status=status,
                candidate_models_observed=observed_models,
                feasible_candidates=feasible_candidates,
                correct_candidates=correct_candidates,
                feasible_correct_candidates=feasible_correct,
                pareto_frontier_candidates=pareto_frontier,
                fastest_correct_model=fastest_correct,
                lowest_resource_correct_model=lowest_res_correct,
                quality_first_candidate=quality_first,
                latency_first_candidate=latency_first,
                no_correct_model=no_correct,
                insufficient_evidence=insufficient_evidence,
                memory_budget_mb=max_sampled_ram_mb,
                per_model_observations=per_model_obs,
            )
        )
    return targets


def export_labels_and_targets(
    experiment_dirs: list[Path],
    corpus_path: Path,
    processed_dir: Path,
    candidate_models: list[str],
    min_available_ram_mb: Optional[float] = None,
    max_sampled_ram_mb: Optional[float] = None,
) -> dict[str, Any]:
    """Load raw experiment records, validate referential integrity, and export labels/targets."""
    samples = load_dataset_samples(corpus_path)
    samples_by_id = {s.sample_id: s for s in samples}

    all_records: list[BenchmarkRecord] = []
    configs_by_exp: dict[str, dict[str, Any]] = {}
    for exp_dir in experiment_dirs:
        cfg_file = exp_dir / "config.json"
        rec_file = exp_dir / "records.jsonl"
        if not rec_file.exists():
            raise FileNotFoundError(f"Missing records.jsonl in {exp_dir}")
        if cfg_file.exists():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            configs_by_exp[cfg["experiment_id"]] = cfg
        with rec_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rec = BenchmarkRecord.model_validate_json(line)
                    if rec.item_id not in samples_by_id:
                        raise ValueError(
                            f"Referential integrity error: sample_id '{rec.item_id}' "
                            f"from {exp_dir} not found in corpus {corpus_path}"
                        )
                    all_records.append(rec)

    labels = build_model_performance_labels(all_records, configs_by_exp, samples_by_id)
    targets = build_routing_targets(
        labels=labels,
        candidate_models=candidate_models,
        samples_by_id=samples_by_id,
        min_available_ram_mb=min_available_ram_mb,
        max_sampled_ram_mb=max_sampled_ram_mb,
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    perf_path = processed_dir / "model_performance.jsonl"
    targets_path = processed_dir / "routing_targets.jsonl"

    with perf_path.open("w", encoding="utf-8") as f_perf:
        for lbl in labels:
            f_perf.write(lbl.model_dump_json() + "\n")

    with targets_path.open("w", encoding="utf-8") as f_tgt:
        for tgt in targets:
            f_tgt.write(tgt.model_dump_json() + "\n")

    labeled_sample_ids = {lbl.sample_id for lbl in labels}
    return {
        "total_corpus_samples": len(samples),
        "benchmarked_sample_count": len(labeled_sample_ids),
        "unbenchmarked_sample_count": len(samples) - len(labeled_sample_ids),
        "model_performance_rows": len(labels),
        "routing_target_rows": len(targets),
        "model_performance_path": str(perf_path),
        "routing_targets_path": str(targets_path),
    }
