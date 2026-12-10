"""Application lifespan, single-instance orchestrator, bounded hardware history, and settings store."""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI

from backend.api.schemas import AppSettingsModel, SettingsPatchRequest
from backend.orchestration.orchestrator import InferenceOrchestrator


class SettingsStore:
    """Thread-safe local JSON settings persistence with hard safety boundaries."""

    def __init__(self, path: Path = Path("data/ui_settings.json")) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._settings = self._load()

    def _load(self) -> AppSettingsModel:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                return AppSettingsModel.model_validate(raw)
            except Exception:
                pass
        return AppSettingsModel()

    def _save(self) -> None:
        self.path.write_text(self._settings.model_dump_json(indent=2), encoding="utf-8")

    def get(self) -> AppSettingsModel:
        with self._lock:
            return self._settings.model_copy(deep=True)

    def update(self, patch: SettingsPatchRequest) -> AppSettingsModel:
        with self._lock:
            data = self._settings.model_dump()
            for k, v in patch.model_dump(exclude_none=True).items():
                data[k] = v
            self._settings = AppSettingsModel.model_validate(data)
            self._save()
            return self._settings.model_copy(deep=True)

    def reset(self) -> AppSettingsModel:
        with self._lock:
            self._settings = AppSettingsModel()
            self._save()
            return self._settings.model_copy(deep=True)


def create_app_lifespan(orchestrator_override: Optional[InferenceOrchestrator] = None):
    """Build FastAPI lifespan context initializing the shared InferenceOrchestrator once."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings_store = SettingsStore(Path("data/ui_settings.json"))
        cfg = settings_store.get()

        if orchestrator_override is not None:
            orch = orchestrator_override
            owns_orch = False
        else:
            orch = InferenceOrchestrator(
                router_dir=Path("models/router/v1"),
                embedding_cache_path=Path("data/embedding_cache.sqlite"),
                exact_cache_path=Path("data/exact_response_cache.sqlite"),
                semantic_cache_path=Path("data/semantic_response_cache.sqlite"),
                telemetry_path=Path("results/live_telemetry.jsonl"),
                performance_registry_path=Path("data/online_performance_registry.json"),
                persist_response_cache_default=cfg.persist_response_cache_opt_in,
                semantic_cache_enabled_default=cfg.semantic_cache_enabled,
                log_content=cfg.telemetry_content_opt_in,
            )
            owns_orch = True

        app.state.orchestrator = orch
        app.state.settings_store = settings_store
        app.state.local_admin_token = os.environ.get("ROUTEMIND_LOCAL_TOKEN") or secrets.token_urlsafe(32)
        app.state.started_at_monotonic = time.monotonic()
        app.state.hardware_history = deque(maxlen=60)
        app.state.history_lock = threading.Lock()
        try:
            yield
        finally:
            if owns_orch:
                orch.shutdown(unload_models=False)

    return lifespan
