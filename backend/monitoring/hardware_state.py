"""Timestamped hardware state manager with TTL freshness and pre-load enforcement."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from backend.features.extractor import HardwareContext
from backend.inference.base import BaseInferenceEngine, RunningModelInfo
from backend.monitoring.hardware_profiler import (
    HardwareInfo,
    HardwareProfiler,
    HardwareSnapshot,
)
from backend.monitoring.resource_guard import ResourceGuard, ResourceSafetyPolicy


class LiveHardwareState(BaseModel):
    """Comprehensive pre-inference system, acceleration, and queue state snapshot."""

    captured_at_utc: str
    captured_monotonic: float
    age_seconds: float = 0.0
    is_stale: bool = False
    cpu_percent: Optional[float] = None
    cpu_physical_cores: Optional[int] = None
    cpu_logical_cores: Optional[int] = None
    ram_total_mb: float
    ram_available_mb: float
    ram_used_mb: float
    ram_percent: float
    gpu_available: bool = False
    gpu_acceleration_info: str = "CPU-only (no verified GPU acceleration)"
    gpu_vram_used_mb: Optional[float] = None
    gpu_vram_free_mb: Optional[float] = None
    gpu_vram_total_mb: Optional[float] = None
    resident_models: list[str] = Field(default_factory=list)
    running_model_details: list[dict[str, Any]] = Field(default_factory=list)
    ollama_server_rss_mb: Optional[float] = None
    ollama_runner_rss_mb: Optional[float] = None
    process_tree_rss_mb: Optional[float] = None
    process_tree_private_mb: Optional[float] = None
    recent_observed_private_mb: Optional[float] = None
    resource_guard_status: str = "ok"
    resource_guard_allowed: bool = True
    resource_guard_reason: Optional[str] = None
    concurrent_inference_requests: int = 0
    current_queue_depth: int = 0
    raw_snapshot: HardwareSnapshot

    def to_hardware_context(
        self,
        configured_num_ctx: int = 1024,
        requested_max_output_tokens: int = 128,
    ) -> HardwareContext:
        """Project live state strictly into pre-inference router input features."""
        return HardwareContext(
            available_ram_mb=float(self.ram_available_mb),
            total_ram_mb=float(self.ram_total_mb),
            cpu_utilization_percent=float(self.cpu_percent or 0.0),
            cpu_physical_cores=int(self.cpu_physical_cores or 1),
            cpu_logical_cores=int(self.cpu_logical_cores or 1),
            available_gpu_vram_mb=self.gpu_vram_free_mb,
            configured_num_ctx=int(configured_num_ctx),
            requested_max_output_tokens=int(requested_max_output_tokens),
            resident_models=list(self.resident_models),
        )


class HardwareStateManager:
    """Thread-safe hardware state cache avoiding expensive scans while keeping loads fresh."""

    def __init__(
        self,
        profiler: Optional[HardwareProfiler] = None,
        resource_guard: Optional[ResourceGuard] = None,
        engine: Optional[BaseInferenceEngine] = None,
        snapshot_ttl_s: float = 2.0,
        load_freshness_s: float = 0.5,
    ) -> None:
        self._profiler = profiler or HardwareProfiler()
        self._guard = resource_guard or ResourceGuard(ResourceSafetyPolicy())
        self._engine = engine
        self.snapshot_ttl_s = max(0.0, float(snapshot_ttl_s))
        self.load_freshness_s = max(0.0, float(load_freshness_s))

        self._lock = threading.Lock()
        self._hardware_info: HardwareInfo = self._profiler.get_hardware_info()
        self._cached_state: Optional[LiveHardwareState] = None
        self._active_requests: int = 0
        self._queue_depth: int = 0
        self._recent_private_mb: Optional[float] = None

    @property
    def hardware_info(self) -> HardwareInfo:
        return self._hardware_info

    @property
    def resource_guard(self) -> ResourceGuard:
        return self._guard

    def update_concurrency(self, active_requests: int, queue_depth: int) -> None:
        with self._lock:
            self._active_requests = max(0, int(active_requests))
            self._queue_depth = max(0, int(queue_depth))

    def record_observed_private_mb(self, value_mb: Optional[float]) -> None:
        if value_mb is not None and value_mb >= 0.0:
            with self._lock:
                self._recent_private_mb = float(value_mb)

    def _query_running_models(self) -> list[RunningModelInfo]:
        if self._engine is None:
            return []
        try:
            return self._engine.get_running_models()
        except Exception:
            return []

    def get_state(
        self,
        force_refresh: bool = False,
        max_age_s: Optional[float] = None,
    ) -> LiveHardwareState:
        """Return recent hardware state or capture a fresh snapshot when expired."""
        ttl = self.snapshot_ttl_s if max_age_s is None else max(0.0, float(max_age_s))
        now_mono = time.monotonic()

        with self._lock:
            if not force_refresh and self._cached_state is not None:
                age = now_mono - self._cached_state.captured_monotonic
                if age <= ttl:
                    return self._cached_state.model_copy(
                        update={
                            "age_seconds": age,
                            "is_stale": False,
                            "concurrent_inference_requests": self._active_requests,
                            "current_queue_depth": self._queue_depth,
                            "recent_observed_private_mb": self._recent_private_mb,
                        }
                    )

        # Capture expensive OS/psutil/HTTP probes outside state update lock when refreshing
        snap = self._profiler.take_snapshot()
        running = self._query_running_models()
        resident_names = [r.name for r in running]
        running_dicts = [r.model_dump() for r in running]

        # Run a baseline system-level ResourceGuard check against current RAM availability
        baseline_guard = self._guard.check_pre_inference(
            snapshot=snap,
            expected_model_size_bytes=None,
            model_already_loaded=True,
        )

        # Preserve unavailable GPU metrics strictly as None rather than guessing 0.0
        if not self._hardware_info.gpu_available:
            gpu_vram_used = None
            gpu_vram_free = None
            gpu_vram_total = None
        else:
            gpu_vram_used = snap.gpu_vram_used_mb
            gpu_vram_free = snap.gpu_vram_free_mb
            gpu_vram_total = snap.gpu_vram_total_mb

        with self._lock:
            state = LiveHardwareState(
                captured_at_utc=snap.timestamp_utc or datetime.now(timezone.utc).isoformat(),
                captured_monotonic=time.monotonic(),
                age_seconds=0.0,
                is_stale=False,
                cpu_percent=snap.cpu_percent,
                cpu_physical_cores=self._hardware_info.physical_cores,
                cpu_logical_cores=self._hardware_info.logical_processors,
                ram_total_mb=snap.ram_total_mb,
                ram_available_mb=snap.ram_available_mb,
                ram_used_mb=snap.ram_used_mb,
                ram_percent=snap.ram_percent,
                gpu_available=self._hardware_info.gpu_available,
                gpu_acceleration_info=self._hardware_info.acceleration_info,
                gpu_vram_used_mb=gpu_vram_used,
                gpu_vram_free_mb=gpu_vram_free,
                gpu_vram_total_mb=gpu_vram_total,
                resident_models=resident_names,
                running_model_details=running_dicts,
                ollama_server_rss_mb=snap.ollama_server_rss_mb,
                ollama_runner_rss_mb=snap.ollama_runner_rss_mb,
                process_tree_rss_mb=snap.process_tree_rss_mb,
                process_tree_private_mb=snap.process_tree_private_mb,
                recent_observed_private_mb=self._recent_private_mb,
                resource_guard_status=baseline_guard.status,
                resource_guard_allowed=baseline_guard.allowed,
                resource_guard_reason=baseline_guard.reason,
                concurrent_inference_requests=self._active_requests,
                current_queue_depth=self._queue_depth,
                raw_snapshot=snap,
            )
            self._cached_state = state
            return state

    def require_fresh_for_model_load(self) -> LiveHardwareState:
        """Enforce a tight-freshness hardware + residency probe immediately before model loading."""
        return self.get_state(force_refresh=False, max_age_s=self.load_freshness_s)

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cached_state = None
