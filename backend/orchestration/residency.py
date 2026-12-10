"""Thread-safe model residency manager with switching cost, hysteresis, and active locks."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from pydantic import BaseModel

from backend.inference.base import BaseInferenceEngine
from backend.monitoring.hardware_state import HardwareStateManager, LiveHardwareState
from backend.orchestration.deadlines import RequestDeadline
from backend.registry.model_registry import LiveCandidateRegistry

logger = logging.getLogger(__name__)

# Cold-load duration estimates (ms) aligned with Phase 4 empirical local measurements
DEFAULT_COLD_LOAD_ESTIMATE_MS: dict[str, float] = {
    "qwen2.5:0.5b": 2685.0,
    "qwen2.5:1.5b": 3692.0,
}
DEFAULT_UNLOAD_OVERHEAD_MS = 150.0


class ResidencyEvent(BaseModel):
    """Audit event logging every model load/unload/skip decision."""

    timestamp_utc: str
    action: str  # "load", "unload", "reuse_warm", "unload_blocked_active"
    model_id: str
    duration_ms: float
    success: bool
    reason: Optional[str] = None


class ResidencyTransitionResult(BaseModel):
    """Outcome of preparing a chosen model for inference."""

    model_id: str
    ready: bool
    switched_model: bool
    unloaded_models: list[str]
    was_already_resident: bool
    switch_overhead_ms: float
    load_duration_ms: Optional[float] = None
    reason: str
    warnings: list[str] = []


class ModelResidencyManager:
    """Manages warm model reuse, safe transitions, active ownership locks, and hysteresis."""

    def __init__(
        self,
        engine: BaseInferenceEngine,
        hardware_manager: HardwareStateManager,
        registry: LiveCandidateRegistry,
        min_residency_seconds: float = 10.0,
        idle_unload_seconds: float = 300.0,
        single_resident_preference: bool = True,
    ) -> None:
        self._engine = engine
        self._hardware = hardware_manager
        self._registry = registry
        self.min_residency_seconds = max(0.0, float(min_residency_seconds))
        self.idle_unload_seconds = max(1.0, float(idle_unload_seconds))
        self.single_resident_preference = bool(single_resident_preference)

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._active_counts: dict[str, int] = {}
        self._unloading: set[str] = set()
        self._loading: set[str] = set()
        self._loaded_since_mono: dict[str, float] = {}
        self._last_used_mono: dict[str, float] = {}
        self._events: list[ResidencyEvent] = []

    def events(self, limit: int = 100) -> list[ResidencyEvent]:
        with self._lock:
            return list(self._events[-limit:])

    def _record_event(
        self, action: str, model_id: str, duration_ms: float, success: bool, reason: Optional[str] = None
    ) -> None:
        self._events.append(
            ResidencyEvent(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                action=action,
                model_id=model_id,
                duration_ms=duration_ms,
                success=success,
                reason=reason,
            )
        )
        if len(self._events) > 500:
            self._events = self._events[-500:]

    def is_model_active(self, model_id: str) -> bool:
        with self._lock:
            return self._active_counts.get(model_id, 0) > 0

    @contextmanager
    def active_session(self, model_id: str) -> Iterator[None]:
        """Hold explicit ownership over a model so concurrent callers cannot unload it mid-inference."""
        with self._cond:
            deadline_wait = time.monotonic() + 10.0
            while model_id in self._unloading:
                rem = deadline_wait - time.monotonic()
                if rem <= 0:
                    raise RuntimeError(f"Timed out waiting for unload of '{model_id}' to finish.")
                self._cond.wait(timeout=min(0.25, rem))
            self._active_counts[model_id] = self._active_counts.get(model_id, 0) + 1
            now = time.monotonic()
            self._loaded_since_mono.setdefault(model_id, now)
            self._last_used_mono[model_id] = now
        try:
            yield
        finally:
            with self._cond:
                cur = self._active_counts.get(model_id, 0)
                if cur <= 1:
                    self._active_counts.pop(model_id, None)
                else:
                    self._active_counts[model_id] = cur - 1
                self._last_used_mono[model_id] = time.monotonic()
                self._cond.notify_all()

    def estimate_switch_cost_ms(
        self,
        candidate_model: str,
        resident_models: list[str],
    ) -> tuple[float, float]:
        """Return (estimated_switch_overhead_ms, penalty_hysteresis_ms)."""
        if candidate_model in resident_models:
            return 0.0, 0.0
        entries = self._registry.get_entries()
        entry = entries.get(candidate_model)
        est_load = (
            float(entry.historical_load_duration_ms)
            if entry and entry.historical_load_duration_ms is not None
            else DEFAULT_COLD_LOAD_ESTIMATE_MS.get(candidate_model, 2000.0)
        )
        est_unload = DEFAULT_UNLOAD_OVERHEAD_MS if resident_models else 0.0
        hysteresis_bonus = 0.0
        with self._lock:
            now = time.monotonic()
            for res_m in resident_models:
                loaded_at = self._loaded_since_mono.get(res_m)
                if loaded_at is not None and (now - loaded_at) < self.min_residency_seconds:
                    hysteresis_bonus = 500.0
                    break
        return est_load + est_unload, hysteresis_bonus

    def safe_unload(self, model_id: str, reason: str = "requested") -> bool:
        """Unload model atomically ONLY if zero active/loading/unloading sessions own it."""
        t0 = time.perf_counter()
        with self._cond:
            if (
                self._active_counts.get(model_id, 0) > 0
                or model_id in self._unloading
                or model_id in self._loading
            ):
                self._record_event(
                    "unload_blocked_active",
                    model_id,
                    0.0,
                    False,
                    f"Cannot unload active or transitioning model: {reason}",
                )
                return False
            self._unloading.add(model_id)

        ok = False
        try:
            ok = self._engine.unload_model(model_id)
        except Exception as exc:
            logger.warning("Unload error for %s: %s", model_id, exc)
            ok = False
        finally:
            dur_ms = (time.perf_counter() - t0) * 1000.0
            with self._cond:
                self._unloading.discard(model_id)
                if ok:
                    self._loaded_since_mono.pop(model_id, None)
                    self._last_used_mono.pop(model_id, None)
                self._record_event("unload", model_id, dur_ms, ok, reason)
                self._cond.notify_all()
        self._registry.mark_loaded(model_id, not ok)
        self._hardware._profiler.invalidate_pid_cache()
        self._hardware.invalidate_cache()
        return ok

    def unload_idle_models(self) -> list[str]:
        """Unload any non-active models whose idle time exceeded `idle_unload_seconds`."""
        now = time.monotonic()
        with self._lock:
            stale = [
                m
                for m, last in self._last_used_mono.items()
                if (now - last) >= self.idle_unload_seconds
                and self._active_counts.get(m, 0) == 0
            ]
        unloaded: list[str] = []
        for m in stale:
            if self.safe_unload(m, reason="idle_timeout"):
                unloaded.append(m)
        return unloaded

    def prepare_model(
        self,
        target_model: str,
        num_ctx: int,
        keep_alive: str | int,
        deadline: RequestDeadline,
    ) -> ResidencyTransitionResult:
        """Verify fresh hardware state & ResourceGuard, switch models safely, and warm-load target."""
        t0 = time.perf_counter()
        warnings: list[str] = []
        deadline.require_remaining("residency_prepare", min_needed_s=0.1)

        # Strict pre-load freshness check mandated by Task C & E
        hw_state: LiveHardwareState = self._hardware.require_fresh_for_model_load()
        resident = list(hw_state.resident_models)
        already_loaded = target_model in resident

        entry = self._registry.get_entries().get(target_model)
        est_size_bytes = (
            int(entry.file_size_bytes)
            if entry and entry.file_size_bytes is not None
            else (int(entry.file_size_mb * 1024 * 1024) if entry and entry.file_size_mb else None)
        )

        # Unload other non-active resident models BEFORE loading target to avoid dual residency OOM
        unloaded: list[str] = []
        switched = False
        if not already_loaded and resident and self.single_resident_preference:
            for other in resident:
                if other == target_model:
                    continue
                if self.safe_unload(other, reason=f"switching_to:{target_model}"):
                    unloaded.append(other)
                    switched = True
                else:
                    warnings.append(
                        f"Could not unload resident model '{other}' before loading '{target_model}'."
                    )
            if unloaded:
                hw_state = self._hardware.require_fresh_for_model_load()
                already_loaded = target_model in hw_state.resident_models

        # Deterministic ResourceGuard enforcement AFTER any unload recovery, NEVER overridden!
        guard_check = self._hardware.resource_guard.check_pre_inference(
            snapshot=hw_state.raw_snapshot,
            expected_model_size_bytes=est_size_bytes,
            model_already_loaded=already_loaded,
        )
        if not guard_check.allowed:
            return ResidencyTransitionResult(
                model_id=target_model,
                ready=False,
                switched_model=switched,
                unloaded_models=unloaded,
                was_already_resident=already_loaded,
                switch_overhead_ms=(time.perf_counter() - t0) * 1000.0,
                reason=guard_check.reason or f"Blocked by ResourceGuard ({guard_check.status})",
                warnings=warnings,
            )

        if already_loaded:
            with self._lock:
                self._last_used_mono[target_model] = time.monotonic()
                self._record_event("reuse_warm", target_model, 0.0, True, "already_resident")
            return ResidencyTransitionResult(
                model_id=target_model,
                ready=True,
                switched_model=False,
                unloaded_models=unloaded,
                was_already_resident=True,
                switch_overhead_ms=(time.perf_counter() - t0) * 1000.0,
                reason="Reusing warm resident model.",
                warnings=warnings,
            )

        deadline.require_remaining("model_load", min_needed_s=0.5)
        with self._cond:
            wait_dl = time.monotonic() + 10.0
            while target_model in self._unloading or target_model in self._loading:
                rem = wait_dl - time.monotonic()
                if rem <= 0:
                    return ResidencyTransitionResult(
                        model_id=target_model,
                        ready=False,
                        switched_model=switched,
                        unloaded_models=unloaded,
                        was_already_resident=False,
                        switch_overhead_ms=(time.perf_counter() - t0) * 1000.0,
                        reason=f"Concurrent transition timeout for '{target_model}'.",
                        warnings=warnings,
                    )
                self._cond.wait(timeout=min(0.25, rem))
            self._loading.add(target_model)
        try:
            load_meta = self._engine.load_model(
                model_name=target_model,
                num_ctx=num_ctx,
                keep_alive=keep_alive,
            )
            wall_ms = float(load_meta.get("wall_duration_ms") or ((time.perf_counter() - t0) * 1000.0))
            self._registry.mark_loaded(target_model, True, load_duration_ms=wall_ms)
            self._hardware._profiler.invalidate_pid_cache()
            self._hardware.invalidate_cache()
            with self._cond:
                now = time.monotonic()
                self._loaded_since_mono[target_model] = now
                self._last_used_mono[target_model] = now
                self._record_event("load", target_model, wall_ms, True, "warm_load")
            return ResidencyTransitionResult(
                model_id=target_model,
                ready=True,
                switched_model=switched,
                unloaded_models=unloaded,
                was_already_resident=False,
                switch_overhead_ms=(time.perf_counter() - t0) * 1000.0,
                load_duration_ms=wall_ms,
                reason="Loaded model cleanly after ResourceGuard verification.",
                warnings=warnings,
            )
        except Exception as exc:
            wall_ms = (time.perf_counter() - t0) * 1000.0
            with self._cond:
                self._record_event("load", target_model, wall_ms, False, str(exc))
            return ResidencyTransitionResult(
                model_id=target_model,
                ready=False,
                switched_model=switched,
                unloaded_models=unloaded,
                was_already_resident=False,
                switch_overhead_ms=wall_ms,
                reason=f"Model load failed: {exc}",
                warnings=warnings,
            )
        finally:
            with self._cond:
                self._loading.discard(target_model)
                self._cond.notify_all()
