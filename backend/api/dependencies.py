"""FastAPI dependency helpers accessing shared app state cleanly."""

from __future__ import annotations

from fastapi import HTTPException, Request

from backend.api.lifespan import SettingsStore
from backend.orchestration.orchestrator import InferenceOrchestrator


def get_orchestrator(request: Request) -> InferenceOrchestrator:
    orch: InferenceOrchestrator | None = getattr(request.app.state, "orchestrator", None)
    if orch is None:
        raise HTTPException(status_code=503, detail="RouteMind orchestrator is not initialized.")
    return orch


def get_settings_store(request: Request) -> SettingsStore:
    store: SettingsStore | None = getattr(request.app.state, "settings_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Settings store is not initialized.")
    return store


def apply_runtime_settings(orch: InferenceOrchestrator, settings_store: SettingsStore) -> None:
    """Propagate safe toggle settings onto shared orchestrator instance cleanly."""
    s = settings_store.get()
    orch.exact_cache.admission.persist_response_content = bool(s.persist_response_cache_opt_in)
    orch.semantic_cache.enabled = bool(s.semantic_cache_enabled)
    orch.semantic_cache.admission.semantic_cache_enabled = bool(s.semantic_cache_enabled)
    orch.semantic_cache.admission.persist_response_content = bool(s.persist_response_cache_opt_in)
    if orch.telemetry is not None:
        orch.telemetry.log_content = bool(s.telemetry_content_opt_in)
