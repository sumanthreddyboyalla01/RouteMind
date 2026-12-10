"""Bounded budget-constrained recovery and fallback subsystem."""

from backend.recovery.budget import DEFAULT_RECOVERY_PROFILES, ProfileName, RecoveryBudget, RecoveryProfileConfig
from backend.recovery.controller import AttemptTelemetry, FallbackController, RecoveryExecutionResult
from backend.recovery.corrective_prompts import build_corrective_prompt, corrective_action_signature
from backend.recovery.policy import AdaptiveRecoveryPolicy, RecoveryActionType, RecoveryDecision

__all__ = [
    "AdaptiveRecoveryPolicy",
    "AttemptTelemetry",
    "DEFAULT_RECOVERY_PROFILES",
    "FallbackController",
    "ProfileName",
    "RecoveryActionType",
    "RecoveryBudget",
    "RecoveryDecision",
    "RecoveryExecutionResult",
    "RecoveryProfileConfig",
    "build_corrective_prompt",
    "corrective_action_signature",
]
