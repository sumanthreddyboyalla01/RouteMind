"""Resource-aware inference safeguards and memory pressure detection."""

from __future__ import annotations

import logging
from typing import Literal, Optional

from pydantic import BaseModel, Field

from backend.monitoring.hardware_profiler import HardwareProfileSummary, HardwareSnapshot

logger = logging.getLogger(__name__)

GuardStatus = Literal[
    "ok",
    "warning_high_ram",
    "blocked_low_ram",
    "blocked_critical_ram",
    "blocked_model_footprint",
    "blocked_sustained_pressure",
]


class ResourceSafetyPolicy(BaseModel):
    """Configurable thresholds protecting consumer hardware from OOM/thrashing."""

    min_available_ram_mb: float = Field(default=2048.0, ge=0.0)
    min_available_ram_loaded_mb: float = Field(default=1024.0, ge=0.0)
    max_ram_percent: float = Field(default=90.0, gt=0.0, le=100.0)
    critical_ram_percent: float = Field(default=95.0, gt=0.0, le=100.0)
    sustained_pressure_samples: int = Field(default=3, ge=1)
    safety_margin_mb: float = Field(default=512.0, ge=0.0)
    abort_on_critical_pressure: bool = True


class ResourceCheckResult(BaseModel):
    """Outcome of a pre-inference or post-inference safety check."""

    allowed: bool
    status: GuardStatus
    ram_available_mb: float
    ram_percent: float
    expected_model_footprint_mb: Optional[float] = None
    consecutive_pressure_events: int = 0
    reason: Optional[str] = None


class ResourceGuard:
    """Evaluates pre-inference memory feasibility and sustained post-inference pressure."""

    def __init__(self, policy: Optional[ResourceSafetyPolicy] = None) -> None:
        self._policy = policy or ResourceSafetyPolicy()
        self._consecutive_pressure_events = 0

    @property
    def policy(self) -> ResourceSafetyPolicy:
        return self._policy

    @property
    def consecutive_pressure_events(self) -> int:
        return self._consecutive_pressure_events

    def reset_pressure_counter(self) -> None:
        self._consecutive_pressure_events = 0

    def check_pre_inference(
        self,
        snapshot: HardwareSnapshot,
        expected_model_size_bytes: Optional[int] = None,
        model_already_loaded: Optional[bool] = None,
    ) -> ResourceCheckResult:
        """Verify memory headroom before loading a model or starting an inference request."""
        footprint_mb = (
            float(expected_model_size_bytes) / (1024.0 * 1024.0)
            if expected_model_size_bytes is not None
            else None
        )

        if (
            self._policy.abort_on_critical_pressure
            and snapshot.ram_percent >= self._policy.critical_ram_percent
        ):
            return ResourceCheckResult(
                allowed=False,
                status="blocked_critical_ram",
                ram_available_mb=snapshot.ram_available_mb,
                ram_percent=snapshot.ram_percent,
                expected_model_footprint_mb=footprint_mb,
                consecutive_pressure_events=self._consecutive_pressure_events,
                reason=(
                    f"System RAM utilization {snapshot.ram_percent:.1f}% reached critical "
                    f"threshold {self._policy.critical_ram_percent:.1f}%"
                ),
            )

        active_min_ram = (
            self._policy.min_available_ram_loaded_mb
            if model_already_loaded is True
            else self._policy.min_available_ram_mb
        )
        if (
            self._policy.abort_on_critical_pressure
            and snapshot.ram_available_mb < active_min_ram
        ):
            return ResourceCheckResult(
                allowed=False,
                status="blocked_low_ram",
                ram_available_mb=snapshot.ram_available_mb,
                ram_percent=snapshot.ram_percent,
                expected_model_footprint_mb=footprint_mb,
                consecutive_pressure_events=self._consecutive_pressure_events,
                reason=(
                    f"Available RAM {snapshot.ram_available_mb:.1f} MB is below configured "
                    f"minimum {active_min_ram:.1f} MB"
                ),
            )

        # Only check model load footprint if the model is not already resident in memory
        if (
            self._policy.abort_on_critical_pressure
            and footprint_mb is not None
            and model_already_loaded is not True
        ):
            required_mb = footprint_mb + self._policy.safety_margin_mb
            if snapshot.ram_available_mb < required_mb:
                return ResourceCheckResult(
                    allowed=False,
                    status="blocked_model_footprint",
                    ram_available_mb=snapshot.ram_available_mb,
                    ram_percent=snapshot.ram_percent,
                    expected_model_footprint_mb=footprint_mb,
                    consecutive_pressure_events=self._consecutive_pressure_events,
                    reason=(
                        f"Available RAM {snapshot.ram_available_mb:.1f} MB is insufficient for "
                        f"unloaded model footprint {footprint_mb:.1f} MB + {self._policy.safety_margin_mb:.1f} MB margin"
                    ),
                )

        if snapshot.ram_percent >= self._policy.max_ram_percent:
            return ResourceCheckResult(
                allowed=True,
                status="warning_high_ram",
                ram_available_mb=snapshot.ram_available_mb,
                ram_percent=snapshot.ram_percent,
                expected_model_footprint_mb=footprint_mb,
                consecutive_pressure_events=self._consecutive_pressure_events,
                reason=(
                    f"High RAM utilization warning: {snapshot.ram_percent:.1f}% >= "
                    f"{self._policy.max_ram_percent:.1f}%"
                ),
            )

        return ResourceCheckResult(
            allowed=True,
            status="ok",
            ram_available_mb=snapshot.ram_available_mb,
            ram_percent=snapshot.ram_percent,
            expected_model_footprint_mb=footprint_mb,
            consecutive_pressure_events=self._consecutive_pressure_events,
        )

    def evaluate_post_inference(
        self, summary: HardwareProfileSummary
    ) -> ResourceCheckResult:
        """Detect sustained memory pressure across inference sessions."""
        peak_pct = summary.sampled_peak_ram_percent
        after_avail = summary.after.ram_available_mb

        is_pressured = (
            peak_pct >= self._policy.max_ram_percent
            or after_avail < self._policy.min_available_ram_loaded_mb
        )
        if is_pressured:
            self._consecutive_pressure_events += 1
        else:
            self._consecutive_pressure_events = 0

        if (
            self._policy.abort_on_critical_pressure
            and peak_pct >= self._policy.critical_ram_percent
        ):
            return ResourceCheckResult(
                allowed=False,
                status="blocked_critical_ram",
                ram_available_mb=after_avail,
                ram_percent=peak_pct,
                consecutive_pressure_events=self._consecutive_pressure_events,
                reason=(
                    f"Sampled peak RAM {peak_pct:.1f}% exceeded critical threshold "
                    f"{self._policy.critical_ram_percent:.1f}%"
                ),
            )

        if (
            self._policy.abort_on_critical_pressure
            and self._consecutive_pressure_events >= self._policy.sustained_pressure_samples
        ):
            return ResourceCheckResult(
                allowed=False,
                status="blocked_sustained_pressure",
                ram_available_mb=after_avail,
                ram_percent=peak_pct,
                consecutive_pressure_events=self._consecutive_pressure_events,
                reason=(
                    f"Sustained memory pressure detected for {self._consecutive_pressure_events} "
                    f"consecutive requests (peak RAM >= {self._policy.max_ram_percent:.1f}% or "
                    f"available < {self._policy.min_available_ram_mb:.1f} MB)"
                ),
            )

        if is_pressured:
            return ResourceCheckResult(
                allowed=True,
                status="warning_high_ram",
                ram_available_mb=after_avail,
                ram_percent=peak_pct,
                consecutive_pressure_events=self._consecutive_pressure_events,
                reason=(
                    f"Memory pressure warning ({self._consecutive_pressure_events}/"
                    f"{self._policy.sustained_pressure_samples}): peak {peak_pct:.1f}%, "
                    f"available {after_avail:.1f} MB"
                ),
            )

        return ResourceCheckResult(
            allowed=True,
            status="ok",
            ram_available_mb=after_avail,
            ram_percent=peak_pct,
            consecutive_pressure_events=0,
        )
