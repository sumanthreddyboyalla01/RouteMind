"""Bounded online operational performance registry (distinct from training priors)."""

from __future__ import annotations

import json
import math
import os
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


def _percentile(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(math.floor(k))
    c = int(math.ceil(k))
    if f == c:
        return float(s[f])
    return float(s[f] * (c - k) + s[c] * (k - f))


class ModelOperationalStats(BaseModel):
    """Runtime-only operational telemetry summary for one model."""

    model_id: str
    total_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    timeout_requests: int = 0
    operational_success_rate: Optional[float] = None
    mean_observed_latency_ms: Optional[float] = None
    recent_latency_p50_ms: Optional[float] = None
    recent_latency_p95_ms: Optional[float] = None
    recent_latency_count: int = 0
    model_load_count: int = 0
    mean_load_duration_ms: Optional[float] = None
    mean_private_memory_mb: Optional[float] = None
    peak_private_memory_mb: Optional[float] = None
    last_successful_inference_utc: Optional[str] = None
    last_failure_category: Optional[str] = None


class OnlinePerformanceRegistry:
    """Tracks bounded runtime latency, load, reliability, and switching stats separately from ML artifacts."""

    def __init__(
        self,
        storage_path: Optional[Path] = Path("data/online_performance_registry.json"),
        window_size: int = 200,
    ) -> None:
        self._storage_path = Path(storage_path) if storage_path else None
        self._window_size = max(10, int(window_size))
        self._lock = threading.Lock()
        self._per_model: dict[str, dict[str, Any]] = {}
        self._total_decisions: int = 0
        self._total_switches: int = 0
        if self._storage_path and self._storage_path.exists():
            self._load()

    def _bucket(self, model_id: str) -> dict[str, Any]:
        if model_id not in self._per_model:
            self._per_model[model_id] = {
                "total_requests": 0,
                "completed_requests": 0,
                "failed_requests": 0,
                "timeout_requests": 0,
                "latency_sum_ms": 0.0,
                "latency_count": 0,
                "recent_latencies_ms": deque(maxlen=self._window_size),
                "load_count": 0,
                "load_sum_ms": 0.0,
                "private_mem_sum_mb": 0.0,
                "private_mem_count": 0,
                "peak_private_memory_mb": None,
                "last_successful_inference_utc": None,
                "last_failure_category": None,
            }
        return self._per_model[model_id]

    def record_observation(
        self,
        model_id: str,
        success: bool,
        latency_ms: Optional[float] = None,
        load_duration_ms: Optional[float] = None,
        is_cold_start: bool = False,
        private_memory_mb: Optional[float] = None,
        failure_category: Optional[str] = None,
        switched_model: bool = False,
    ) -> None:
        """Record an operational inference outcome without touching semantic quality priors."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._total_decisions += 1
            if switched_model:
                self._total_switches += 1
            b = self._bucket(model_id)
            b["total_requests"] += 1
            if success:
                b["completed_requests"] += 1
                b["last_successful_inference_utc"] = now_iso
                if latency_ms is not None and latency_ms >= 0.0:
                    val = float(latency_ms)
                    b["latency_sum_ms"] += val
                    b["latency_count"] += 1
                    b["recent_latencies_ms"].append(val)
            else:
                b["failed_requests"] += 1
                if failure_category and "timeout" in failure_category.lower():
                    b["timeout_requests"] += 1
                b["last_failure_category"] = failure_category or "runtime_error"

            if is_cold_start or (load_duration_ms is not None and load_duration_ms > 500.0):
                if load_duration_ms is not None and load_duration_ms >= 0.0:
                    b["load_count"] += 1
                    b["load_sum_ms"] += float(load_duration_ms)

            if private_memory_mb is not None and private_memory_mb > 0.0:
                pm = float(private_memory_mb)
                b["private_mem_sum_mb"] += pm
                b["private_mem_count"] += 1
                peak = b["peak_private_memory_mb"]
                b["peak_private_memory_mb"] = pm if peak is None else max(peak, pm)

            if self._storage_path is not None:
                self._save_locked()

    def get_model_stats(self, model_id: str) -> ModelOperationalStats:
        with self._lock:
            b = self._per_model.get(model_id)
            if not b:
                return ModelOperationalStats(model_id=model_id)
            tot = int(b["total_requests"])
            recent = list(b["recent_latencies_ms"])
            return ModelOperationalStats(
                model_id=model_id,
                total_requests=tot,
                completed_requests=int(b["completed_requests"]),
                failed_requests=int(b["failed_requests"]),
                timeout_requests=int(b["timeout_requests"]),
                operational_success_rate=(b["completed_requests"] / tot) if tot else None,
                mean_observed_latency_ms=(
                    b["latency_sum_ms"] / b["latency_count"] if b["latency_count"] else None
                ),
                recent_latency_p50_ms=_percentile(recent, 50.0),
                recent_latency_p95_ms=_percentile(recent, 95.0),
                recent_latency_count=len(recent),
                model_load_count=int(b["load_count"]),
                mean_load_duration_ms=(
                    b["load_sum_ms"] / b["load_count"] if b["load_count"] else None
                ),
                mean_private_memory_mb=(
                    b["private_mem_sum_mb"] / b["private_mem_count"]
                    if b["private_mem_count"]
                    else None
                ),
                peak_private_memory_mb=b["peak_private_memory_mb"],
                last_successful_inference_utc=b["last_successful_inference_utc"],
                last_failure_category=b["last_failure_category"],
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            models = sorted(self._per_model.keys())
        stats = {m: self.get_model_stats(m).model_dump() for m in models}
        with self._lock:
            return {
                "total_decisions": self._total_decisions,
                "total_switches": self._total_switches,
                "switch_frequency": (
                    self._total_switches / self._total_decisions
                    if self._total_decisions > 0
                    else 0.0
                ),
                "models": stats,
            }

    def _save_locked(self) -> None:
        if self._storage_path is None:
            return
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            "total_decisions": self._total_decisions,
            "total_switches": self._total_switches,
            "per_model": {
                m: {
                    **{k: v for k, v in b.items() if k != "recent_latencies_ms"},
                    "recent_latencies_ms": list(b["recent_latencies_ms"]),
                }
                for m, b in self._per_model.items()
            },
        }
        tmp = self._storage_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        os.replace(tmp, self._storage_path)

    def _load(self) -> None:
        try:
            data = json.loads(self._storage_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
            self._total_decisions = int(data.get("total_decisions", 0))
            self._total_switches = int(data.get("total_switches", 0))
            for m, b in (data.get("per_model") or {}).items():
                recent = deque(b.get("recent_latencies_ms") or [], maxlen=self._window_size)
                b["recent_latencies_ms"] = recent
                self._per_model[m] = b
        except Exception:
            self._per_model = {}
            self._total_decisions = 0
            self._total_switches = 0
