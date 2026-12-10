"""Dataset loading, compatibility validation, and target assembly for RouteMind training."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from pydantic import BaseModel

from backend.datasets.schema import DatasetSample, load_dataset_samples
from backend.evaluation.labels import ModelPerformanceLabel
from backend.features.extractor import (
    CandidateModelMetadata,
    HardwareContext,
    compute_candidate_training_priors,
    default_candidate_catalog,
)
from benchmarks.reporting import BenchmarkRecord


class PairedObservationDataset(BaseModel):
    """Leakage-free assembled observations ready for feature extraction and training."""

    model_config = {"arbitrary_types_allowed": True}

    split_name: str
    sample_ids: list[str]
    model_ids: list[str]
    prompts: list[str]
    hardware_contexts: list[HardwareContext]
    candidates: list[CandidateModelMetadata]
    # Targets (unavailable telemetry retained as NaN with boolean mask=False)
    y_quality: Any  # float32 (N,) - 1.0 correct, 0.0 incorrect, NaN unevaluated/incomplete
    quality_mask: Any  # bool (N,)
    y_end_to_end_success: Any  # float32 (N,) - 1.0 correct, 0.0 incorrect/timeout/fail, NaN unevaluated
    end_to_end_mask: Any  # bool (N,)
    y_completed: Any  # float32 (N,) - 1.0 completed, 0.0 timeout/fail/interrupted
    y_log_latency: Any  # float32 (N,) - log1p(ms) when completed, else NaN
    y_latency_ms: Any  # float32 (N,)
    latency_mask: Any  # bool (N,)
    y_memory_mb: Any  # float32 (N,) - sampled_peak_process_tree_private_mb, else NaN
    memory_mask: Any  # bool (N,)
    summary: dict[str, Any]


def load_compatible_records(
    experiment_dirs: Sequence[Path],
    expected_models: Sequence[str],
    expected_mode: str = "warm",
    expected_num_ctx: int = 1024,
    expected_temperature: float = 0.0,
) -> tuple[list[BenchmarkRecord], dict[str, dict[str, Any]]]:
    """Load raw BenchmarkRecords verifying strict generation & model-digest compatibility."""
    configs_by_exp: dict[str, dict[str, Any]] = {}
    records_by_key: dict[tuple[str, str, int, str], BenchmarkRecord] = {}
    ref_digests: dict[str, str] = {}

    for exp_dir in experiment_dirs:
        exp_path = Path(exp_dir)
        cfg_file = exp_path / "config.json"
        rec_file = exp_path / "records.jsonl"
        if not cfg_file.exists() or not rec_file.exists():
            raise FileNotFoundError(f"Missing config.json or records.jsonl in {exp_path}")
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

        if list(cfg.get("models") or []) != list(expected_models):
            raise ValueError(
                f"Incompatible models in {exp_path}: {cfg.get('models')} != {list(expected_models)}"
            )
        if cfg.get("mode") != expected_mode:
            raise ValueError(
                f"Incompatible mode in {exp_path}: {cfg.get('mode')} != {expected_mode}"
            )
        if int(cfg.get("num_ctx", -1)) != expected_num_ctx:
            raise ValueError(
                f"Incompatible num_ctx in {exp_path}: {cfg.get('num_ctx')} != {expected_num_ctx}"
            )
        if abs(float(cfg.get("temperature", -1.0)) - expected_temperature) > 1e-6:
            raise ValueError(
                f"Incompatible temperature in {exp_path}: {cfg.get('temperature')} != {expected_temperature}"
            )

        model_meta = cfg.get("model_metadata") or {}
        for m in expected_models:
            dig = (model_meta.get(m) or {}).get("digest")
            if dig:
                if m in ref_digests and ref_digests[m] != dig:
                    raise ValueError(
                        f"Model digest mismatch for {m} in {exp_path}: {dig} != {ref_digests[m]}"
                    )
                ref_digests[m] = dig

        exp_id = str(cfg["experiment_id"])
        configs_by_exp[exp_id] = cfg

        for line in rec_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = BenchmarkRecord.model_validate_json(line)
            if rec.model not in expected_models:
                continue
            key = (rec.item_id, rec.model, rec.repetition, rec.execution_mode)
            records_by_key[key] = rec

    ordered = [records_by_key[k] for k in sorted(records_by_key.keys())]
    return ordered, configs_by_exp


def assemble_split_dataset(
    split_name: str,
    samples: Sequence[DatasetSample],
    labels: Sequence[ModelPerformanceLabel],
    candidate_models: Sequence[str],
    candidate_catalog: dict[str, CandidateModelMetadata],
    configs_by_exp: Optional[dict[str, dict[str, Any]]] = None,
    cpu_physical_cores: int = 10,
    cpu_logical_cores: int = 16,
    default_total_ram_mb: float = 16077.0,
) -> PairedObservationDataset:
    """Build aligned training/validation/test rows enforcing strict split & pair integrity."""
    samples_by_id: dict[str, DatasetSample] = {s.sample_id: s for s in samples}
    for s in samples:
        if s.split != split_name:
            raise ValueError(
                f"Sample {s.sample_id} has split={s.split}, expected {split_name}"
            )

    filtered_labels = [
        lbl
        for lbl in labels
        if lbl.sample_id in samples_by_id and lbl.model_id in candidate_models
    ]

    # Validate zero cross-split leakage
    for lbl in filtered_labels:
        sample = samples_by_id[lbl.sample_id]
        if lbl.split != sample.split or lbl.split != split_name:
            raise ValueError(
                f"Split mismatch for {lbl.sample_id}: label={lbl.split}, sample={sample.split}, expected={split_name}"
            )

    # Order deterministically by (sample_id, model_id, repetition_id)
    filtered_labels.sort(key=lambda l: (l.sample_id, l.model_id, l.repetition_id))

    sample_ids: list[str] = []
    model_ids: list[str] = []
    prompts: list[str] = []
    hw_contexts: list[HardwareContext] = []
    candidates: list[CandidateModelMetadata] = []

    y_qual: list[float] = []
    m_qual: list[bool] = []
    y_e2e: list[float] = []
    m_e2e: list[bool] = []
    y_comp: list[float] = []
    y_log_lat: list[float] = []
    y_lat_ms: list[float] = []
    m_lat: list[bool] = []
    y_mem: list[float] = []
    m_mem: list[bool] = []

    for lbl in filtered_labels:
        sample = samples_by_id[lbl.sample_id]
        cfg = (configs_by_exp or {}).get(lbl.experiment_id) or {}
        hw_info = cfg.get("hardware") or {}
        tot_ram = float(hw_info.get("ram_total_mb") or default_total_ram_mb)
        phys_cores = int(hw_info.get("cpu_physical_cores") or cpu_physical_cores)
        log_cores = int(hw_info.get("cpu_logical_cores") or cpu_logical_cores)

        avail_ram = (
            float(lbl.available_ram_mb)
            if lbl.available_ram_mb is not None
            else max(2048.0, tot_ram - float(lbl.memory_before_inference_mb or tot_ram * 0.5))
        )
        cpu_pct = float(lbl.cpu_utilization) if lbl.cpu_utilization is not None else 0.0
        num_ctx = int((lbl.runtime_configuration or {}).get("num_ctx") or 1024)
        # Pre-inference residency: warm runs keep model resident after warmup; cold runs start unloaded
        resident = [] if lbl.is_cold_start else [lbl.model_id]

        hw_ctx = HardwareContext(
            available_ram_mb=avail_ram,
            total_ram_mb=tot_ram,
            cpu_utilization_percent=cpu_pct,
            cpu_physical_cores=phys_cores,
            cpu_logical_cores=log_cores,
            available_gpu_vram_mb=None,
            configured_num_ctx=num_ctx,
            requested_max_output_tokens=int(sample.maximum_output_tokens),
            resident_models=resident,
        )

        sample_ids.append(lbl.sample_id)
        model_ids.append(lbl.model_id)
        prompts.append(sample.prompt)
        hw_contexts.append(hw_ctx)
        candidates.append(candidate_catalog[lbl.model_id])

        is_completed = lbl.response_status == "completed"
        y_comp.append(1.0 if is_completed else 0.0)

        if is_completed and lbl.correctness_score is not None:
            q_val = float(lbl.correctness_score)
            y_qual.append(q_val)
            m_qual.append(True)
            y_e2e.append(q_val)
            m_e2e.append(True)
        else:
            y_qual.append(float("nan"))
            m_qual.append(False)
            if not is_completed:
                y_e2e.append(0.0)
                m_e2e.append(True)
            else:
                y_e2e.append(float("nan"))
                m_e2e.append(False)

        if is_completed and lbl.inference_latency_ms is not None and lbl.inference_latency_ms >= 0:
            lat = float(lbl.inference_latency_ms)
            y_lat_ms.append(lat)
            y_log_lat.append(math.log1p(lat))
            m_lat.append(True)
        else:
            y_lat_ms.append(float("nan"))
            y_log_lat.append(float("nan"))
            m_lat.append(False)

        if lbl.sampled_peak_process_tree_private_mb is not None:
            y_mem.append(float(lbl.sampled_peak_process_tree_private_mb))
            m_mem.append(True)
        else:
            y_mem.append(float("nan"))
            m_mem.append(False)

    # Check paired completeness
    by_sid_models: dict[str, set[str]] = {}
    for sid, mid in zip(sample_ids, model_ids):
        by_sid_models.setdefault(sid, set()).add(mid)
    paired_queries = sum(1 for ms in by_sid_models.values() if set(candidate_models).issubset(ms))

    summary = {
        "split": split_name,
        "total_rows": len(sample_ids),
        "unique_queries": len(by_sid_models),
        "paired_complete_queries": paired_queries,
        "quality_valid_rows": int(sum(m_qual)),
        "quality_positive_rows": int(sum(1 for v, m in zip(y_qual, m_qual) if m and v >= 0.5)),
        "latency_valid_rows": int(sum(m_lat)),
        "memory_valid_rows": int(sum(m_mem)),
        "model_row_counts": dict(Counter(model_ids)),
    }

    return PairedObservationDataset(
        split_name=split_name,
        sample_ids=sample_ids,
        model_ids=model_ids,
        prompts=prompts,
        hardware_contexts=hw_contexts,
        candidates=candidates,
        y_quality=np.asarray(y_qual, dtype=np.float32),
        quality_mask=np.asarray(m_qual, dtype=bool),
        y_end_to_end_success=np.asarray(y_e2e, dtype=np.float32),
        end_to_end_mask=np.asarray(m_e2e, dtype=bool),
        y_completed=np.asarray(y_comp, dtype=np.float32),
        y_log_latency=np.asarray(y_log_lat, dtype=np.float32),
        y_latency_ms=np.asarray(y_lat_ms, dtype=np.float32),
        latency_mask=np.asarray(m_lat, dtype=bool),
        y_memory_mb=np.asarray(y_mem, dtype=np.float32),
        memory_mask=np.asarray(m_mem, dtype=bool),
        summary=summary,
    )
