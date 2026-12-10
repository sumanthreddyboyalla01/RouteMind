"""Shared recovery budgets and multi-objective recovery profiles for RouteMind Phase 5."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from backend.orchestration.deadlines import RequestDeadline
from backend.verification.base import VerificationMode

ProfileName = Literal["fast", "balanced", "reliable", "memory_constrained"]


class RecoveryProfileConfig(BaseModel):
    """Configurable trade-off profile bounding retries, model switches, and safety margins."""

    name: ProfileName = "balanced"
    max_attempts: int = 2
    max_model_transitions: int = 1
    verification_mode: VerificationMode = "verified"
    confidence_threshold: float = 0.45
    latency_penalty_weight: float = 0.15
    switch_penalty_weight: float = 0.20
    memory_penalty_weight: float = 0.10
    min_ram_headroom_mb: float = 2048.0
    allow_cross_model_escalation: bool = True
    allow_same_model_retry: bool = True
    allow_deterministic_solver_fallback: bool = True
    abstain_on_persistent_invalid: bool = True
    cache_enabled_default: bool = True
    semantic_cache_enabled_default: bool = False


DEFAULT_RECOVERY_PROFILES: dict[str, RecoveryProfileConfig] = {
    "fast": RecoveryProfileConfig(
        name="fast",
        max_attempts=1,
        max_model_transitions=0,
        verification_mode="advisory",
        confidence_threshold=0.0,
        allow_cross_model_escalation=False,
        allow_same_model_retry=False,
        allow_deterministic_solver_fallback=False,
        abstain_on_persistent_invalid=False,
    ),
    "balanced": RecoveryProfileConfig(
        name="balanced",
        max_attempts=2,
        max_model_transitions=1,
        verification_mode="verified",
        confidence_threshold=0.45,
        latency_penalty_weight=0.15,
        switch_penalty_weight=0.20,
        memory_penalty_weight=0.10,
        allow_cross_model_escalation=True,
        allow_same_model_retry=True,
        allow_deterministic_solver_fallback=True,
        abstain_on_persistent_invalid=False,
    ),
    "reliable": RecoveryProfileConfig(
        name="reliable",
        max_attempts=2,
        max_model_transitions=1,
        verification_mode="verified",
        confidence_threshold=0.55,
        latency_penalty_weight=0.08,
        switch_penalty_weight=0.12,
        memory_penalty_weight=0.08,
        allow_cross_model_escalation=True,
        allow_same_model_retry=True,
        allow_deterministic_solver_fallback=True,
        abstain_on_persistent_invalid=True,
    ),
    "memory_constrained": RecoveryProfileConfig(
        name="memory_constrained",
        max_attempts=2,
        max_model_transitions=0,
        verification_mode="verified",
        confidence_threshold=0.45,
        latency_penalty_weight=0.12,
        switch_penalty_weight=0.35,
        memory_penalty_weight=0.35,
        min_ram_headroom_mb=2560.0,
        allow_cross_model_escalation=False,
        allow_same_model_retry=True,
        allow_deterministic_solver_fallback=True,
        abstain_on_persistent_invalid=True,
    ),
}


@dataclass
class RecoveryBudget:
    """Mutable per-request budget tracking shared across all attempts (never resets deadline)."""

    deadline: RequestDeadline
    max_attempts: int = 2
    max_model_transitions: int = 1
    total_output_token_budget: int = 256
    verification_budget_ms: float = 500.0
    max_recovery_overhead_ms: Optional[float] = None
    attempts_used: int = 0
    transitions_used: int = 0
    tokens_used: int = 0
    verification_ms_used: float = 0.0
    recovery_ms_used: float = 0.0
    executed_signatures: set[str] = field(default_factory=set)

    def remaining_attempts(self) -> int:
        return max(0, self.max_attempts - self.attempts_used)

    def remaining_transitions(self) -> int:
        return max(0, self.max_model_transitions - self.transitions_used)

    def remaining_tokens(self) -> int:
        return max(0, self.total_output_token_budget - self.tokens_used)

    def can_attempt(self, min_seconds: float = 0.25) -> tuple[bool, Optional[str]]:
        if self.attempts_used >= self.max_attempts:
            return False, f"max_attempts_exhausted ({self.attempts_used}/{self.max_attempts})"
        if self.deadline.remaining_seconds() < min_seconds:
            return False, f"deadline_exhausted ({self.deadline.remaining_ms():.0f} ms left)"
        if self.tokens_used >= self.total_output_token_budget:
            return False, f"token_budget_exhausted ({self.tokens_used}/{self.total_output_token_budget})"
        if (
            self.max_recovery_overhead_ms is not None
            and self.attempts_used >= 1
            and self.recovery_ms_used >= self.max_recovery_overhead_ms
        ):
            return False, f"recovery_overhead_exhausted ({self.recovery_ms_used:.0f} ms)"
        return True, None

    def next_token_limit(self, requested_max_tokens: int) -> int:
        rem = self.remaining_tokens()
        if rem <= 0:
            return 0
        return max(1, min(int(requested_max_tokens), rem))
