"""Cache status and safe manual clearing endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from backend.api.dependencies import get_orchestrator, require_local_admin_token
from backend.api.schemas import CacheClearRequest
from backend.orchestration.orchestrator import InferenceOrchestrator

router = APIRouter(prefix="/cache", tags=["cache"])


@router.get("/status")
def cache_status(orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    return orch.cache_status()


@router.post("/clear")
def cache_clear(
    body: CacheClearRequest,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
    _auth: str = Depends(require_local_admin_token),
) -> dict[str, Any]:
    exact_c = 0
    sem_c = 0
    emb_c = 0
    if body.target in ("exact", "all"):
        exact_c = orch.exact_cache.clear()
    if body.target in ("semantic", "all"):
        sem_c = orch.semantic_cache.clear()
    if body.target in ("embedding", "all"):
        if orch.predictor is not None and orch.predictor.embedding_provider._cache is not None:
            emb_c = orch.predictor.embedding_provider._cache.invalidate()
    return {
        "target": body.target,
        "cleared": {"exact": exact_c, "semantic": sem_c, "embedding": emb_c},
        "current_status": orch.cache_status(),
    }
