"""End-to-end request deadline tracking across preprocessing, queueing, loading, and inference."""

from __future__ import annotations

import time
from dataclasses import dataclass


class DeadlineExceededError(TimeoutError):
    """Raised when a request exhausts its total end-to-end lifecycle budget."""

    def __init__(self, stage: str, elapsed_ms: float, budget_s: float) -> None:
        self.stage = stage
        self.elapsed_ms = elapsed_ms
        self.budget_s = budget_s
        super().__init__(
            f"Request deadline exceeded during '{stage}' after {elapsed_ms:.1f} ms "
            f"(budget={budget_s:.2f}s)."
        )


@dataclass(frozen=True)
class RequestDeadline:
    """Immutable monotonic deadline anchored at request admission (never reset mid-flight)."""

    timeout_seconds: float
    start_monotonic: float

    @classmethod
    def start(cls, timeout_seconds: float) -> "RequestDeadline":
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be strictly positive.")
        return cls(
            timeout_seconds=float(timeout_seconds),
            start_monotonic=time.monotonic(),
        )

    @property
    def deadline_monotonic(self) -> float:
        return self.start_monotonic + self.timeout_seconds

    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.start_monotonic)

    def elapsed_ms(self) -> float:
        return self.elapsed_seconds() * 1000.0

    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def remaining_ms(self) -> float:
        return self.remaining_seconds() * 1000.0

    def is_expired(self) -> bool:
        return time.monotonic() >= self.deadline_monotonic

    def require_remaining(
        self,
        stage: str,
        min_needed_s: float = 0.0,
    ) -> float:
        rem = self.remaining_seconds()
        if rem <= max(0.0, float(min_needed_s)):
            raise DeadlineExceededError(
                stage=stage,
                elapsed_ms=self.elapsed_ms(),
                budget_s=self.timeout_seconds,
            )
        return rem
