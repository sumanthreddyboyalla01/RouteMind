"""FastAPI dependency helpers accessing shared app state & local session token auth."""

from __future__ import annotations

import hmac
import re
from typing import Optional

from fastapi import Header, HTTPException, Request

from backend.api.lifespan import SettingsStore
from backend.orchestration.orchestrator import InferenceOrchestrator

_TOKEN_FORMAT_RE = re.compile(r"^[A-Za-z0-9_\-\.]{8,256}$")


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


def require_local_admin_token(
    request: Request,
    x_routemind_token: Optional[str] = Header(default=None, alias="X-RouteMind-Token"),
    authorization: Optional[str] = Header(default=None),
) -> str:
    """Enforce per-session local token on state-changing admin endpoints (A07 single-user local CSRF/auth gate)."""
    expected = str(getattr(request.app.state, "local_admin_token", "") or "")
    provided = x_routemind_token or ""
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if (
        not expected
        or not provided
        or not provided.isascii()
        or not _TOKEN_FORMAT_RE.match(provided)
        or not hmac.compare_digest(provided.encode("ascii"), expected.encode("ascii"))
    ):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid local session authorization token (X-RouteMind-Token).",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return provided


def apply_runtime_settings(orch: InferenceOrchestrator, settings_store: SettingsStore) -> None:
    """Propagate safe toggle settings onto shared orchestrator instance cleanly."""
    s = settings_store.get()
    orch.exact_cache.admission.persist_response_content = bool(s.persist_response_cache_opt_in)
    orch.semantic_cache.enabled = bool(s.semantic_cache_enabled)
    orch.semantic_cache.admission.semantic_cache_enabled = bool(s.semantic_cache_enabled)
    orch.semantic_cache.admission.persist_response_content = bool(s.persist_response_cache_opt_in)
    if orch.telemetry is not None:
        orch.telemetry.log_content = bool(s.telemetry_content_opt_in)
