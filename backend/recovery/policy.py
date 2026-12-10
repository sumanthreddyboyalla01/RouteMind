"""Adaptive multi-objective recovery policy grounded in verification, residency, and safety."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

from backend.monitoring.hardware_state import LiveHardwareState
from backend.monitoring.resource_guard import ResourceGuard
from backend.orchestration.residency import ModelResidencyManager
from backend.recovery.budget import RecoveryBudget, RecoveryProfileConfig
from backend.verification.base import VerificationResult
from backend.verification.taxonomy import RECOVERABLE_RESPONSE_FAILURES

RecoveryActionType = Literal[
    "accept",
    "retry_same_model",
    "escalate_model",
    "return_deterministic_solver",
    "return_unverified",
    "abstain",
]


class RecoveryDecision(BaseModel):
    """Explicit post-verification decision with provenance and cost justification."""

    action: RecoveryActionType
    target_model: Optional[str] = None
    reason: str
    utility_score: float = 0.0
    estimated_switch_ms: float = 0.0
    estimated_additional_latency_ms: float = 0.0
    probability_basis: str = "deterministic_rule_and_cost_penalty"
    abstain_reason: Optional[str] = None


class AdaptiveRecoveryPolicy:
    """Selects the cheapest reliable action after response verification."""

    def __init__(self, profile: Optional[RecoveryProfileConfig] = None) -> None:
        self.profile = profile or RecoveryProfileConfig()

    def decide(
        self,
        verification: VerificationResult,
        current_model: str,
        candidate_models: list[str],
        predicted_probabilities: dict[str, float],
        budget: RecoveryBudget,
        hardware_state: LiveHardwareState,
        residency_manager: ModelResidencyManager,
        guard: ResourceGuard,
        already_streamed_to_user: bool = False,
        executed_signatures: Optional[set[str]] = None,
        candidate_ram_mb: Optional[dict[str, float]] = None,
    ) -> RecoveryDecision:
        """Choose the lowest-cost recovery or acceptance action under shared budgets."""
        # 1. Verified pass -> accept immediately
        if verification.status == "VERIFIED":
            return RecoveryDecision(
                action="accept",
                target_model=current_model,
                reason=f"Verified ({verification.scope}): {verification.evidence}",
                utility_score=1.0,
            )

        # 2. If interactive streaming already emitted provisional tokens to stdout, NEVER overwrite!
        if already_streamed_to_user:
            return RecoveryDecision(
                action="return_unverified",
                target_model=current_model,
                reason=(
                    "Interactive stream already displayed provisional output to user; returning with "
                    f"verification status={verification.status} rather than mutating emitted tokens."
                ),
                utility_score=0.0,
            )

        # 3. Advisory / unsupported / benign uncertain checks: do not waste switch cost
        if verification.status in ("UNCERTAIN", "UNSUPPORTED"):
            # Only retry/abstain if strict profile explicitly requests it AND actionable failure exists
            if not verification.recovery_recommended:
                if (
                    self.profile.name == "reliable"
                    and verification.status == "UNSUPPORTED"
                    and predicted_probabilities.get(current_model, 1.0) < self.profile.confidence_threshold
                ):
                    # Try larger candidate if strictly affordable without heavy thrashing, else return unverified
                    return RecoveryDecision(
                        action="return_unverified",
                        target_model=current_model,
                        reason=(
                            f"Task verification unsupported ({verification.scope}); returned unverified output "
                            "rather than falsely rejecting open-ended prompt."
                        ),
                    )
                return RecoveryDecision(
                    action="return_unverified",
                    target_model=current_model,
                    reason=f"Format/uncertainty outcome ({verification.status}): {verification.evidence}",
                )

        # 4. INVALID response with deterministic solver candidate?
        # Check remaining budget FIRST before recommending any retry or escalation!
        can_try, budget_err = budget.can_attempt(min_seconds=0.4)
        recoverable = any(c in RECOVERABLE_RESPONSE_FAILURES for c in verification.failure_categories)

        if not can_try or not recoverable:
            if (
                verification.deterministic_answer is not None
                and self.profile.allow_deterministic_solver_fallback
            ):
                return RecoveryDecision(
                    action="return_deterministic_solver",
                    target_model=None,
                    reason=(
                        f"Recovery budget unavailable ({budget_err}); returning verified deterministic AST solver result "
                        "distinct from LLM generation."
                    ),
                )
            if self.profile.abstain_on_persistent_invalid:
                return RecoveryDecision(
                    action="abstain",
                    target_model=current_model,
                    abstain_reason=budget_err or f"verification_failed:{verification.failure_categories}",
                    reason=f"Abstaining: verification failed ({verification.failure_categories}) and {budget_err or 'unrecoverable'}.",
                )
            return RecoveryDecision(
                action="return_unverified",
                target_model=current_model,
                reason=f"Budget exhausted ({budget_err}); returning invalid/unverified output transparently.",
            )

        # Evaluate affordable candidate recovery options cleanly using bounded costs
        options: list[RecoveryDecision] = []
        sig_set = executed_signatures or set()
        ram_map = candidate_ram_mb or {"qwen2.5:0.5b": 750.0, "qwen2.5:1.5b": 1400.0}

        # Option A: Same-model corrective retry (0 model switch cost!)
        if self.profile.allow_same_model_retry:
            same_sig = f"retry_same_model:{current_model}:{','.join(verification.failure_categories)}"
            if same_sig not in sig_set:
                rem_ms = budget.deadline.remaining_ms()
                est_lat = 550.0 if "0.5b" in current_model else 900.0
                if est_lat + 200.0 <= rem_ms:
                    # Conservative deterministic improvement estimate for format/truncation fixes
                    fmt_fixable = bool(
                        set(verification.failure_categories)
                        & {"invalid_json", "missing_required_fields", "formatting_violation", "truncation", "repetition"}
                    )
                    est_gain = 0.55 if fmt_fixable else 0.20
                    util = (
                        est_gain
                        - self.profile.latency_penalty_weight * min(1.0, est_lat / 3000.0)
                        - self.profile.memory_penalty_weight * min(1.0, ram_map.get(current_model, 900.0) / 2000.0)
                    )
                    options.append(
                        RecoveryDecision(
                            action="retry_same_model",
                            target_model=current_model,
                            reason=(
                                f"Same-model corrective retry on resident {current_model} "
                                f"(zero switch overhead, utility={util:.3f})."
                            ),
                            utility_score=util,
                            estimated_switch_ms=0.0,
                            estimated_additional_latency_ms=est_lat,
                        )
                    )

        # Option B: Cross-model escalation (requires remaining transitions, ResourceGuard approval, deadline budget)
        if self.profile.allow_cross_model_escalation and budget.remaining_transitions() > 0:
            rem_ms = budget.deadline.remaining_ms()
            for cand in candidate_models:
                if cand == current_model:
                    continue
                if "3.5:4b" in cand or not hardware_state.resource_guard_allowed:
                    continue
                if hardware_state.ram_available_mb < self.profile.min_ram_headroom_mb:
                    continue
                esc_sig = f"escalate_model:{cand}"
                if esc_sig in sig_set:
                    continue
                needed_ram = ram_map.get(cand, 1400.0)
                guard_ok = guard.check_pre_inference(
                    snapshot=hardware_state.raw_snapshot,
                    expected_model_size_bytes=int(needed_ram * 1024 * 1024),
                    model_already_loaded=(cand in hardware_state.resident_models),
                )
                if not guard_ok.allowed:
                    continue
                sw_ms, hyst_ms = residency_manager.estimate_switch_cost_ms(
                    cand, hardware_state.resident_models
                )
                est_gen_ms = 900.0 if "1.5b" in cand else 500.0
                tot_est = sw_ms + est_gen_ms
                if tot_est + 300.0 > rem_ms:
                    continue
                p_curr = predicted_probabilities.get(current_model, 0.4)
                p_cand = predicted_probabilities.get(cand, 0.65 if "1.5b" in cand else 0.45)
                est_gain = max(0.25, (p_cand - p_curr) + 0.35)
                util = (
                    est_gain
                    - self.profile.latency_penalty_weight * min(1.0, tot_est / 5000.0)
                    - self.profile.switch_penalty_weight * min(1.0, (sw_ms + hyst_ms) / 4000.0)
                    - self.profile.memory_penalty_weight * min(1.0, needed_ram / 2000.0)
                )
                options.append(
                    RecoveryDecision(
                        action="escalate_model",
                        target_model=cand,
                        reason=(
                            f"Escalate to {cand} (switch={sw_ms:.0f}ms, P_cand={p_cand:.2f}, "
                            f"utility={util:.3f})."
                        ),
                        utility_score=util,
                        estimated_switch_ms=sw_ms,
                        estimated_additional_latency_ms=tot_est,
                    )
                )

        if options:
            best = max(options, key=lambda o: (round(o.utility_score, 6), -o.estimated_additional_latency_ms))
            # If negative utility on arithmetic AND deterministic solver is available, prefer deterministic solver!
            if (
                best.utility_score < 0.0
                and verification.deterministic_answer is not None
                and self.profile.allow_deterministic_solver_fallback
            ):
                return RecoveryDecision(
                    action="return_deterministic_solver",
                    target_model=None,
                    reason=(
                        "Escalation/retry utility negative under budget/switch cost; returning explicit "
                        "deterministic solver answer."
                    ),
                )
            return best

        # Fallback if neither retry nor escalation fits budget/headroom
        if (
            verification.deterministic_answer is not None
            and self.profile.allow_deterministic_solver_fallback
        ):
            return RecoveryDecision(
                action="return_deterministic_solver",
                target_model=None,
                reason="No LLM recovery fit remaining budget/RAM headroom; returning explicit deterministic solver result.",
            )
        if self.profile.abstain_on_persistent_invalid:
            return RecoveryDecision(
                action="abstain",
                target_model=current_model,
                abstain_reason=f"unrecoverable_within_budget:{verification.failure_categories}",
                reason="Abstaining: no feasible recovery option fit remaining deadline/RAM headroom.",
            )
        return RecoveryDecision(
            action="return_unverified",
            target_model=current_model,
            reason="No recovery option affordable under remaining deadline/RAM; returning initial response marked INVALID.",
        )
