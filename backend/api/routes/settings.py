"""Validated runtime & UI settings endpoints preserving ResourceGuard boundaries."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from backend.api.dependencies import apply_runtime_settings, get_orchestrator, get_settings_store, require_local_admin_token
from backend.api.lifespan import SettingsStore
from backend.api.schemas import SettingsPatchRequest
from backend.orchestration.orchestrator import InferenceOrchestrator

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("")
def get_settings(
    store: SettingsStore = Depends(get_settings_store),
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    return {
        "settings": store.get().model_dump(),
        "non_overridable_safety_policy": orch.safety_policy.model_dump(),
        "privacy_notice": (
            "Response cache disk persistence and telemetry prompt logging remain disabled by default. "
            "Hardware safety thresholds are enforced server-side and cannot be weakened via UI settings."
        ),
    }


@router.patch("")
def patch_settings(
    patch: SettingsPatchRequest,
    store: SettingsStore = Depends(get_settings_store),
    orch: InferenceOrchestrator = Depends(get_orchestrator),
    _auth: str = Depends(require_local_admin_token),
) -> dict[str, Any]:
    updated = store.update(patch)
    apply_runtime_settings(orch, store)
    return {"settings": updated.model_dump(), "updated": True}


@router.post("/reset")
def reset_settings(
    store: SettingsStore = Depends(get_settings_store),
    orch: InferenceOrchestrator = Depends(get_orchestrator),
    _auth: str = Depends(require_local_admin_token),
) -> dict[str, Any]:
    reset_val = store.reset()
    apply_runtime_settings(orch, store)
    return {"settings": reset_val.model_dump(), "reset": True}
