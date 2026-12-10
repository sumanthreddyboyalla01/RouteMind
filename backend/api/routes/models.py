"""Live model registry discovery, operational stats, and guarded load/unload controls."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from backend.api.dependencies import get_orchestrator, require_local_admin_token
from backend.api.schemas import validate_safe_identifier
from backend.orchestration.deadlines import RequestDeadline
from backend.orchestration.orchestrator import InferenceOrchestrator

router = APIRouter(prefix="/models", tags=["models"])


def _enrich_entry(eid: str, e: Any, perf_models: dict[str, Any], supported_set: set[str]) -> dict[str, Any]:
    d = e.model_dump()
    d["router_supported"] = eid in supported_set
    d["operational_stats"] = perf_models.get(eid)
    return d


@router.get("")
def list_models(orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    entries = orch.registry.refresh(orch.engine, force=True)
    perf = orch.performance_registry.snapshot()
    perf_models = perf.get("models") or {}
    supported_set = (
        set(orch.predictor.candidate_catalog.keys())
        if orch.predictor is not None
        else set()
    )
    items = [_enrich_entry(mid, entries[mid], perf_models, supported_set) for mid in sorted(entries.keys())]
    return {
        "models": items,
        "excluded_by_default": sorted(mid for mid, e in entries.items() if e.excluded_by_policy),
        "operational_totals": {
            "total_decisions": perf.get("total_decisions", 0),
            "total_switches": perf.get("total_switches", 0),
            "switch_frequency": perf.get("switch_frequency", 0.0),
        },
    }


@router.get("/performance")
def model_performance(orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    return orch.performance_registry.snapshot()


@router.get("/{model_id:path}")
def get_model(model_id: str, orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    try:
        safe_id = validate_safe_identifier(model_id, "model_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    entries = orch.registry.refresh(orch.engine, force=False)
    if safe_id not in entries:
        raise HTTPException(status_code=404, detail=f"Model '{safe_id}' not found in registry.")
    perf_models = (orch.performance_registry.snapshot().get("models") or {})
    supported_set = (
        set(orch.predictor.candidate_catalog.keys()) if orch.predictor is not None else set()
    )
    return _enrich_entry(safe_id, entries[safe_id], perf_models, supported_set)


@router.post("/{model_id}/load")
def load_model(
    model_id: str,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
    _auth: str = Depends(require_local_admin_token),
) -> dict[str, Any]:
    try:
        safe_id = validate_safe_identifier(model_id, "model_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    entries = orch.registry.refresh(orch.engine, force=True)
    if safe_id not in entries:
        raise HTTPException(status_code=404, detail=f"Model '{safe_id}' not found.")
    if entries[safe_id].excluded_by_policy:
        raise HTTPException(
            status_code=403,
            detail=f"Model '{safe_id}' is excluded from default routing/loading due to memory safety policy.",
        )

    if orch.scheduler.stats().get("active_requests", 0) > 0:
        raise HTTPException(
            status_code=409,
            detail="Scheduler currently has active inference execution; retry manual model load when idle.",
        )

    dl = RequestDeadline.start(60.0)
    res = orch.residency.prepare_model(target_model=safe_id, num_ctx=1024, keep_alive="5m", deadline=dl)
    if not res.ready:
        raise HTTPException(status_code=409, detail=res.reason)
    return res.model_dump()


@router.post("/{model_id}/unload")
def unload_model(
    model_id: str,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
    _auth: str = Depends(require_local_admin_token),
) -> dict[str, Any]:
    try:
        safe_id = validate_safe_identifier(model_id, "model_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if orch.residency.is_model_active(safe_id) or orch.scheduler.stats().get("active_requests", 0) > 0:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot unload '{safe_id}' while an inference request is actively running on it.",
        )
    ok = orch.residency.safe_unload(safe_id, reason="manual_api_unload")
    return {"model_id": safe_id, "unloaded": ok}
