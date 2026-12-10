"""Allowlisted historical benchmark & experiment artifact explorer (zero arbitrary FS reads)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.api.schemas import validate_safe_identifier

router = APIRouter(prefix="/experiments", tags=["experiments"])

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SANITISED_ARCHIVE_ROOT = _REPO_ROOT / "datasets" / "benchmarks" / "recorded_experiments"


def _resolve_exp_dir(rel_dir: Path) -> Path:
    """Resolve experiment artifact directory: live results/ first, fallback to committed sanitized snapshots."""
    live = _REPO_ROOT / rel_dir
    if live.exists():
        return live
    sanitized = _SANITISED_ARCHIVE_ROOT / rel_dir.name
    if sanitized.exists():
        return sanitized
    return live

# Strictly allowlisted historical benchmark directories mapped to known experiment IDs
_EXPERIMENT_CATALOG: dict[str, dict[str, Any]] = {
    "phase1_4b_pilot": {
        "phase": "Phase 1",
        "title": "Phase 1 Reference Pilot (qwen3.5:4b, 3 prompts)",
        "dir": Path("results/exp_20261209_144321_9edc64"),
        "dataset_version": "dev_v1.0.0",
        "summary_file": "summary.json",
        "notes": "Measured severe CPU latency (34.2s mean) & 98.4% RAM saturation, leading to excluding 4B by default.",
    },
    "phase2_full_corpus": {
        "phase": "Phase 2",
        "title": "Phase 2 Full Cross-Model Corpus Analytics (1,017 paired queries)",
        "dir": Path("results/analytics_full_corpus"),
        "dataset_version": "routemind_v2.0.0",
        "summary_file": "analytics_summary.json",
        "notes": "1,017 paired queries × 2 lightweight models = 2,034 real CPU observations across 10 task categories.",
    },
    "phase3_router_training": {
        "phase": "Phase 3",
        "title": "Phase 3 Multi-Task Router Validation, Calibration & Ablations",
        "dir": Path("results/router_phase3"),
        "dataset_version": "routemind_v2.0.0",
        "summary_file": "validation_report.json",
        "notes": "Validation selection (n=150 queries / 300 obs) + temperature calibration (T=1.016) + 6-way ablation study.",
    },
    "phase3_router_test": {
        "phase": "Phase 3",
        "title": "Phase 3 Frozen Held-Out Test Evaluation (150 unseen queries)",
        "dir": Path("results/router_phase3"),
        "dataset_version": "routemind_v2.0.0",
        "summary_file": "test_evaluation_report.json",
        "notes": "Frozen test evaluation (ROC-AUC 0.7851, cached routing 1.19ms). Neural balanced vs 1.5B shows no accuracy gain.",
    },
    "phase4_live_smoke": {
        "phase": "Phase 4",
        "title": "Phase 4 Live Smoke Orchestration (10 queries × 8 policies)",
        "dir": Path("results/live_smoke_v4"),
        "dataset_version": "live_eval_v4",
        "summary_file": "summary.json",
        "notes": "Smoke check with cold vs warm, embedding cache miss vs hit, and 3-way concurrency validation.",
    },
    "phase4_live_pilot": {
        "phase": "Phase 4",
        "title": "Phase 4 Controlled Live Orchestration Benchmark (30 queries × 9 policies)",
        "dir": Path("results/live_benchmark_v4"),
        "dataset_version": "live_eval_v4",
        "summary_file": "summary.json",
        "notes": "Demonstrated cold switch tax (~2.8s vs 785ms static 1.5B) eliminated by switching_aware (823ms, 0 switches).",
    },
    "phase5_adaptive_smoke": {
        "phase": "Phase 5",
        "title": "Phase 5 Adaptive Verification & Cache Smoke (9 queries × 4 policies)",
        "dir": Path("results/adaptive_smoke_v5"),
        "dataset_version": "adaptive_v5.0.0",
        "summary_file": "summary.json",
        "notes": "Smoke validation: +3/-0 recoveries under adaptive, 475ms->1.41ms exact hit, 0% held-out semantic false reuse.",
    },
    "phase5_adaptive_eval": {
        "phase": "Phase 5",
        "title": "Phase 5 Frozen Evaluation & Ablation Study (36 queries × 7 policies)",
        "dir": Path("results/adaptive_eval_v5"),
        "dataset_version": "adaptive_v5.0.0",
        "summary_file": "summary.json",
        "notes": "small_first_fallback: 50.0%->71.4% pure-LLM (+6/-0, 0 switches, 763.1MB RAM); neural_residency_fallback: 78.6% (McNemar p=1.0 vs 1.5B).",
    },
    "phase7_final_eval": {
        "phase": "Phase 7",
        "title": "Phase 7 Frozen Independent Evaluation & Pareto Study (99 stratified queries × 7 policies = 693 runs)",
        "dir": Path("results/phase7_final_eval"),
        "dataset_version": "routemind_final_v7",
        "summary_file": "summary.json",
        "notes": "Pareto frontier across accuracy/latency/RAM: always_0.5b (10.0%, 628.7ms, 773.4MB), small_first_same_retry (15.6%, +8/-0 recoveries, 0 switches, 783.7MB), switching_aware_v2 (17.8%, 794.5MB), neural_residency_fallback (28.9%, McNemar p=7.6e-5 vs 0.5b), always_1.5b (38.9%, 1453.7MB).",
    },
}


def _resolve_experiment(experiment_id: str) -> dict[str, Any]:
    try:
        safe_id = validate_safe_identifier(experiment_id, "experiment_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    meta = _EXPERIMENT_CATALOG.get(safe_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Unknown experiment '{safe_id}'.")
    return {"id": safe_id, **meta}


def _list_plots(exp_dir: Path) -> list[dict[str, str]]:
    pdir = exp_dir / "plots"
    if not pdir.exists():
        return []
    plots = []
    for f in sorted(pdir.iterdir()):
        if f.is_file() and f.suffix.lower() in (".png", ".svg"):
            data_file = f.with_suffix(".data.json")
            plots.append(
                {
                    "name": f.name,
                    "format": f.suffix.lower().lstrip("."),
                    "has_data_json": str(data_file.exists()).lower(),
                }
            )
    return plots


@router.get("/demo-bundle")
def recorded_demo_bundle() -> dict[str, Any]:
    """Read-only recorded portfolio bundle strictly built from frozen experiment artifacts."""
    try:
        meta_path = _REPO_ROOT / "models/router/v1/metadata.json"
        p5_path = _resolve_exp_dir(Path("results/adaptive_eval_v5")) / "summary.json"
        p4_path = _resolve_exp_dir(Path("results/live_benchmark_v4")) / "summary.json"
        p3_path = _resolve_exp_dir(Path("results/router_phase3")) / "test_evaluation_report.json"
        p7_path = _resolve_exp_dir(Path("results/phase7_final_eval")) / "summary.json"

        missing = [str(p.name) for p in (meta_path, p5_path, p4_path, p3_path) if not p.exists()]
        if missing:
            raise HTTPException(
                status_code=503,
                detail=f"Recorded demo bundle artifacts unavailable cleanly: {', '.join(missing)}.",
            )
        router_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        p5_sum = json.loads(p5_path.read_text(encoding="utf-8"))
        p4_sum = json.loads(p4_path.read_text(encoding="utf-8"))
        p3_test = json.loads(p3_path.read_text(encoding="utf-8"))
        p7_sum = json.loads(p7_path.read_text(encoding="utf-8")) if p7_path.exists() else None
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Failed loading recorded demo bundle cleanly.") from exc

    return {
        "is_recorded_demo": True,
        "demo_label": "RECORDED DEMO DATA — Historical Experiment Snapshots (Not Live Hardware or Inference)",
        "router_metadata": {
            "exported_at_utc": router_meta.get("exported_at_utc"),
            "total_parameters": router_meta.get("total_parameters"),
            "input_dim": router_meta.get("input_dim"),
            "embedding_model": router_meta.get("embedding_provider"),
            "embedding_dim": router_meta.get("embedding_dim"),
            "supported_candidates": router_meta.get("supported_candidates"),
            "selected_architecture": router_meta.get("selected_architecture"),
        },
        "phase3_heldout_summary": p3_test.get("quality_head"),
        "phase4_live_benchmark": p4_sum,
        "phase5_adaptive_eval": p5_sum,
        "phase7_final_eval": p7_sum,
    }


@router.get("")
def list_experiments() -> dict[str, Any]:
    items = []
    for eid, meta in _EXPERIMENT_CATALOG.items():
        d: Path = _resolve_exp_dir(meta["dir"])
        sfile = d / meta["summary_file"]
        items.append(
            {
                "experiment_id": eid,
                "phase": meta["phase"],
                "title": meta["title"],
                "dataset_version": meta["dataset_version"],
                "available": sfile.exists(),
                "plots_count": len(_list_plots(d)),
                "notes": meta["notes"],
            }
        )
    return {"experiments": items}


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str) -> dict[str, Any]:
    info = _resolve_experiment(experiment_id)
    d: Path = _resolve_exp_dir(info["dir"])
    sfile = d / info["summary_file"]
    if not sfile.exists():
        raise HTTPException(status_code=404, detail="Experiment summary artifact missing on disk.")
    data = json.loads(sfile.read_text(encoding="utf-8"))
    cfg_path = d / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else None
    return {
        "experiment_id": info["id"],
        "phase": info["phase"],
        "title": info["title"],
        "dataset_version": info["dataset_version"],
        "notes": info["notes"],
        "provenance": "historical_recorded_experiment",
        "config": cfg,
        "summary": data,
        "plots": _list_plots(d),
    }


@router.get("/{experiment_id}/metrics")
def get_experiment_metrics(experiment_id: str) -> dict[str, Any]:
    info = _resolve_experiment(experiment_id)
    d: Path = _resolve_exp_dir(info["dir"])
    sfile = d / info["summary_file"]
    if not sfile.exists():
        raise HTTPException(status_code=404, detail="Experiment summary missing.")
    return {
        "experiment_id": info["id"],
        "provenance": "historical_recorded_experiment",
        "metrics": json.loads(sfile.read_text(encoding="utf-8")),
    }


@router.get("/{experiment_id}/plots")
def list_experiment_plots(experiment_id: str) -> dict[str, Any]:
    info = _resolve_experiment(experiment_id)
    d: Path = _resolve_exp_dir(info["dir"])
    plots = _list_plots(d)
    enriched = []
    for p in plots:
        img_p = d / "plots" / p["name"]
        dj = img_p.with_suffix(".data.json")
        enriched.append(
            {
                **p,
                "url": f"/api/v1/experiments/{info['id']}/plots/{p['name']}",
                "data": json.loads(dj.read_text(encoding="utf-8")) if dj.exists() else None,
            }
        )
    return {"experiment_id": info["id"], "plots": enriched}


@router.get("/{experiment_id}/plots/{plot_name}")
def get_experiment_plot_file(experiment_id: str, plot_name: str):
    info = _resolve_experiment(experiment_id)
    try:
        safe_plot = validate_safe_identifier(plot_name, "plot_name")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pdir = (_resolve_exp_dir(info["dir"]) / "plots").resolve()
    target = (pdir / safe_plot).resolve()
    if not target.is_relative_to(pdir) or not target.exists() or target.suffix.lower() not in (".png", ".svg"):
        raise HTTPException(status_code=404, detail="Plot file not found.")
    media = "image/svg+xml" if target.suffix.lower() == ".svg" else "image/png"
    return FileResponse(target, media_type=media)
