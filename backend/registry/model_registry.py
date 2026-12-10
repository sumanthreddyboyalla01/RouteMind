"""Live candidate model registry verifying Ollama discovery and router digests."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from backend.features.extractor import (
    CandidateModelMetadata,
    default_candidate_catalog,
    parse_param_count_billions,
)
from backend.inference.base import BaseInferenceEngine, ModelInfo, RunningModelInfo

logger = logging.getLogger(__name__)

DigestStatus = Literal[
    "verified",
    "mismatch",
    "unvalidated_new_model",
    "unavailable",
]
ModelHealthStatus = Literal["healthy", "degraded", "unavailable"]

# Verified known Phase 3 training digests for installed quantized models
VERIFIED_TRAINING_DIGESTS: dict[str, str] = {
    "qwen2.5:0.5b": "a8b0c51577010a279d933d14c2a8ab4b268079d44c5c8830c0a93900f1827c67",
    "qwen2.5:1.5b": "65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b",
}

DEFAULT_EXCLUDED_MODELS: frozenset[str] = frozenset({"qwen3.5:4b"})


class LiveCandidateEntry(BaseModel):
    """Synchronized metadata, digest validation, and health for one local LLM candidate."""

    model_id: str
    digest: Optional[str] = None
    expected_digest: Optional[str] = None
    digest_status: DigestStatus = "unavailable"
    quantization_format: Optional[str] = None
    parameter_count: Optional[str] = None
    parameter_billions: Optional[float] = None
    file_size_bytes: Optional[int] = None
    file_size_mb: Optional[float] = None
    supported_context_limit: Optional[int] = None
    available: bool = False
    loaded: bool = False
    excluded_by_policy: bool = False
    excluded_reason: Optional[str] = None
    router_supported: bool = False
    health: ModelHealthStatus = "unavailable"
    historical_load_duration_ms: Optional[float] = None
    historical_resource_estimate_mb: Optional[float] = None
    last_successful_execution_utc: Optional[str] = None
    consecutive_failures: int = 0
    recent_failure_info: Optional[str] = None
    catalog_metadata: Optional[CandidateModelMetadata] = None


class LiveCandidateRegistry:
    """Maintains verified live candidate state synchronized against Ollama."""

    def __init__(
        self,
        catalog: Optional[dict[str, CandidateModelMetadata]] = None,
        expected_digests: Optional[dict[str, str]] = None,
        supported_candidates: Optional[Sequence[str]] = None,
        excluded_models: Sequence[str] = ("qwen3.5:4b",),
        discovery_ttl_s: float = 5.0,
    ) -> None:
        self._catalog = dict(catalog or default_candidate_catalog())
        self._expected_digests = dict(
            expected_digests if expected_digests is not None else VERIFIED_TRAINING_DIGESTS
        )
        self._supported_set = (
            set(supported_candidates)
            if supported_candidates is not None
            else set(self._catalog.keys())
        )
        self._excluded_set = set(excluded_models)
        self._discovery_ttl_s = max(0.0, float(discovery_ttl_s))

        self._lock = threading.Lock()
        self._entries: dict[str, LiveCandidateEntry] = {}
        self._last_sync_mono: float = 0.0
        self._initialize_defaults()

    def _initialize_defaults(self) -> None:
        for mid, meta in self._catalog.items():
            self._entries[mid] = LiveCandidateEntry(
                model_id=mid,
                expected_digest=self._expected_digests.get(mid),
                digest_status="unavailable",
                quantization_format=meta.quantization_level,
                parameter_billions=meta.parameter_billions,
                file_size_mb=meta.file_size_mb,
                available=False,
                loaded=False,
                excluded_by_policy=(mid in self._excluded_set),
                excluded_reason=(
                    "Excluded from default routing due to host RAM constraints"
                    if mid in self._excluded_set
                    else None
                ),
                router_supported=(mid in self._supported_set),
                health="unavailable",
                historical_resource_estimate_mb=meta.estimated_runtime_ram_mb,
                catalog_metadata=meta,
            )

    def refresh(
        self,
        engine: BaseInferenceEngine,
        force: bool = False,
    ) -> dict[str, LiveCandidateEntry]:
        """Synchronize installed models and residency state from runtime."""
        now_mono = time.monotonic()
        with self._lock:
            if not force and self._last_sync_mono > 0 and (now_mono - self._last_sync_mono) <= self._discovery_ttl_s:
                return {k: v.model_copy(deep=True) for k, v in self._entries.items()}

        installed: list[ModelInfo] = []
        running: list[RunningModelInfo] = []
        runtime_reachable = True
        try:
            installed = engine.list_models()
            running = engine.get_running_models()
        except Exception as exc:
            runtime_reachable = False
            logger.warning("Candidate discovery failed against runtime: %s", exc)

        installed_by_name = {m.name: m for m in installed}
        running_names = {r.name for r in running}

        with self._lock:
            all_ids = set(self._catalog.keys()) | set(installed_by_name.keys())
            for mid in sorted(all_ids):
                prev = self._entries.get(mid)
                meta = self._catalog.get(mid)
                info = installed_by_name.get(mid)
                excluded = mid in self._excluded_set
                router_ok = mid in self._supported_set
                exp_dig = self._expected_digests.get(mid)

                if info is None:
                    self._entries[mid] = LiveCandidateEntry(
                        model_id=mid,
                        expected_digest=exp_dig,
                        digest_status="unavailable",
                        quantization_format=meta.quantization_level if meta else None,
                        parameter_billions=meta.parameter_billions if meta else None,
                        file_size_mb=meta.file_size_mb if meta else None,
                        available=False,
                        loaded=False,
                        excluded_by_policy=excluded,
                        excluded_reason=(
                            "Excluded from default routing (exceeds host memory budget)"
                            if excluded
                            else ("Runtime unreachable" if not runtime_reachable else "Not installed")
                        ),
                        router_supported=router_ok,
                        health="unavailable",
                        historical_load_duration_ms=prev.historical_load_duration_ms if prev else None,
                        historical_resource_estimate_mb=(
                            prev.historical_resource_estimate_mb
                            if prev and prev.historical_resource_estimate_mb is not None
                            else (meta.estimated_runtime_ram_mb if meta else None)
                        ),
                        last_successful_execution_utc=prev.last_successful_execution_utc if prev else None,
                        consecutive_failures=prev.consecutive_failures if prev else 0,
                        recent_failure_info=prev.recent_failure_info if prev else None,
                        catalog_metadata=meta,
                    )
                    continue

                if not router_ok:
                    dig_status: DigestStatus = "unvalidated_new_model"
                elif exp_dig and info.digest and info.digest != exp_dig:
                    dig_status = "mismatch"
                elif exp_dig and not info.digest:
                    dig_status = "mismatch"
                else:
                    dig_status = "verified"

                size_mb = (
                    (float(info.size_bytes) / (1024.0 * 1024.0))
                    if info.size_bytes is not None
                    else (meta.file_size_mb if meta else None)
                )
                prev_fails = prev.consecutive_failures if prev else 0
                health: ModelHealthStatus = "degraded" if prev_fails >= 3 else "healthy"

                self._entries[mid] = LiveCandidateEntry(
                    model_id=mid,
                    digest=info.digest,
                    expected_digest=exp_dig,
                    digest_status=dig_status,
                    quantization_format=info.quantization_level or (meta.quantization_level if meta else None),
                    parameter_count=info.parameter_size,
                    parameter_billions=(
                        meta.parameter_billions
                        if meta is not None
                        else parse_param_count_billions(info.parameter_size)
                    ),
                    file_size_bytes=info.size_bytes,
                    file_size_mb=size_mb,
                    supported_context_limit=info.context_length,
                    available=True,
                    loaded=(mid in running_names),
                    excluded_by_policy=excluded,
                    excluded_reason=(
                        "Excluded from default routing (high RAM pressure on 16GB CPU host)"
                        if excluded
                        else None
                    ),
                    router_supported=router_ok,
                    health=health,
                    historical_load_duration_ms=prev.historical_load_duration_ms if prev else None,
                    historical_resource_estimate_mb=(
                        prev.historical_resource_estimate_mb
                        if prev and prev.historical_resource_estimate_mb is not None
                        else (meta.estimated_runtime_ram_mb if meta else size_mb)
                    ),
                    last_successful_execution_utc=prev.last_successful_execution_utc if prev else None,
                    consecutive_failures=prev_fails,
                    recent_failure_info=prev.recent_failure_info if prev else None,
                    catalog_metadata=meta,
                )

            if runtime_reachable:
                self._last_sync_mono = time.monotonic()
            return {k: v.model_copy(deep=True) for k, v in self._entries.items()}

    def get_entries(self, include_excluded: bool = True) -> dict[str, LiveCandidateEntry]:
        with self._lock:
            return {
                k: v.model_copy(deep=True)
                for k, v in self._entries.items()
                if include_excluded or not v.excluded_by_policy
            }

    def mark_loaded(self, model_id: str, loaded: bool, load_duration_ms: Optional[float] = None) -> None:
        with self._lock:
            entry = self._entries.get(model_id)
            if entry is None:
                return
            entry.loaded = loaded
            if load_duration_ms is not None and load_duration_ms >= 0.0:
                if entry.historical_load_duration_ms is None:
                    entry.historical_load_duration_ms = float(load_duration_ms)
                else:
                    entry.historical_load_duration_ms = (
                        0.7 * entry.historical_load_duration_ms + 0.3 * float(load_duration_ms)
                    )

    def record_execution_outcome(
        self,
        model_id: str,
        success: bool,
        failure_info: Optional[str] = None,
        load_duration_ms: Optional[float] = None,
        observed_private_mb: Optional[float] = None,
    ) -> None:
        with self._lock:
            entry = self._entries.get(model_id)
            if entry is None:
                return
            if success:
                entry.consecutive_failures = 0
                entry.recent_failure_info = None
                entry.last_successful_execution_utc = datetime.now(timezone.utc).isoformat()
                if entry.available:
                    entry.health = "healthy"
            else:
                entry.consecutive_failures += 1
                entry.recent_failure_info = failure_info or "Execution failed"
                if entry.consecutive_failures >= 3:
                    entry.health = "degraded"

            if load_duration_ms is not None and load_duration_ms >= 0.0:
                if entry.historical_load_duration_ms is None:
                    entry.historical_load_duration_ms = float(load_duration_ms)
                else:
                    entry.historical_load_duration_ms = (
                        0.7 * entry.historical_load_duration_ms + 0.3 * float(load_duration_ms)
                    )
            if observed_private_mb is not None and observed_private_mb > 0.0:
                if entry.historical_resource_estimate_mb is None:
                    entry.historical_resource_estimate_mb = float(observed_private_mb)
                else:
                    entry.historical_resource_estimate_mb = (
                        0.8 * entry.historical_resource_estimate_mb + 0.2 * float(observed_private_mb)
                    )
