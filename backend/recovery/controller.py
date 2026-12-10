"""Bounded fallback execution controller executing safely within outer scheduler slot."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from backend.recovery.budget import RecoveryBudget
from backend.recovery.corrective_prompts import build_corrective_prompt, corrective_action_signature
from backend.recovery.policy import AdaptiveRecoveryPolicy, RecoveryActionType, RecoveryDecision
from backend.verification.base import VerificationContext, VerificationResult
from backend.verification.engine import VerificationEngine


class AttemptTelemetry(BaseModel):
    """Structured per-attempt trace preserved in OrchestrationResponse & LiveTelemetryLogger."""

    attempt_index: int
    model_id: str
    action_type: str  # "initial" | "retry_same_model" | "escalate_model"
    prompt_template_id: str = "original"
    completed: bool
    latency_ms: float
    generated_tokens: Optional[int] = None
    verification_status: Optional[str] = None
    verification_scope: Optional[str] = None
    failure_categories: list[str] = Field(default_factory=list)
    error_type: Optional[str] = None
    response_text: Optional[str] = None


class RecoveryExecutionResult(BaseModel):
    """Consolidated result returned by FallbackController back to InferenceOrchestrator."""

    final_text: str
    final_model: str
    final_source: str  # "llm_initial" | "llm_retry" | "llm_fallback" | "deterministic_solver" | "abstained"
    initial_verification: VerificationResult
    final_verification: VerificationResult
    recovery_action: RecoveryActionType
    recovery_reason: str
    attempts: list[AttemptTelemetry] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: Optional[str] = None
    model_switches_during_recovery: int = 0
    total_generated_tokens: int = 0
    budget_exhaustion_reason: Optional[str] = None
    final_inference_response: Optional[Any] = None


class FallbackController:
    """Bounded multi-attempt recovery loop running inside the single outer scheduler lease.

    Guarantees:
    - Zero nested scheduler acquisitions (eliminates re-entry deadlocks cleanly).
    - Never restarts RequestDeadline.
    - Deduplicates recovery action signatures.
    - Separates deterministic_solver output cleanly from LLM output.
    """

    def __init__(
        self,
        verification_engine: VerificationEngine,
        recovery_policy: AdaptiveRecoveryPolicy,
    ) -> None:
        self.verification_engine = verification_engine
        self.recovery_policy = recovery_policy

    def run_recovery_loop(
        self,
        original_query: str,
        initial_model: str,
        initial_text: str,
        initial_done_reason: Optional[str],
        initial_tokens: Optional[int],
        initial_latency_ms: float,
        initial_inf_response: Any,
        verification_ctx_template: VerificationContext,
        budget: RecoveryBudget,
        candidate_models: list[str],
        predicted_probabilities: dict[str, float],
        hardware_state_getter: Callable[[], Any],
        residency_manager: Any,
        guard: Any,
        execute_attempt_fn: Callable[[str, str, int], dict[str, Any]],
        already_streamed_to_user: bool = False,
        predicted_confidence_initial: Optional[float] = None,
    ) -> RecoveryExecutionResult:
        """Verify initial generation and execute at most bounded recovery within shared budgets."""
        # Record initial attempt inside budget
        budget.attempts_used = 1
        budget.tokens_used += int(initial_tokens or 0)

        init_ctx = verification_ctx_template.model_copy(
            update={
                "query": original_query,
                "response_text": initial_text,
                "done_reason": initial_done_reason,
                "predicted_confidence": predicted_confidence_initial,
            }
        )
        t_v0 = time.perf_counter()
        init_ver = self.verification_engine.verify(
            init_ctx, mode_override=self.recovery_policy.profile.verification_mode
        )
        budget.verification_ms_used += (time.perf_counter() - t_v0) * 1000.0

        attempts: list[AttemptTelemetry] = [
            AttemptTelemetry(
                attempt_index=1,
                model_id=initial_model,
                action_type="initial",
                prompt_template_id="original",
                completed=True,
                latency_ms=initial_latency_ms,
                generated_tokens=initial_tokens,
                verification_status=init_ver.status,
                verification_scope=init_ver.scope,
                failure_categories=list(init_ver.failure_categories),
                response_text=initial_text,
            )
        ]

        cur_text = initial_text
        cur_model = initial_model
        cur_ver = init_ver
        cur_inf = initial_inf_response
        cur_source = "llm_initial"
        switches = 0
        budget_exhaustion: Optional[str] = None
        last_decision = RecoveryDecision(
            action="accept" if init_ver.status == "VERIFIED" else "return_unverified",
            target_model=initial_model,
            reason="Initial verdict",
        )
        executed_sigs: set[str] = set()

        while True:
            hw_state = hardware_state_getter()
            decision = self.recovery_policy.decide(
                verification=cur_ver,
                current_model=cur_model,
                candidate_models=candidate_models,
                predicted_probabilities=predicted_probabilities,
                budget=budget,
                hardware_state=hw_state,
                residency_manager=residency_manager,
                guard=guard,
                already_streamed_to_user=already_streamed_to_user,
                executed_signatures=executed_sigs,
            )
            last_decision = decision

            if decision.action == "accept":
                return RecoveryExecutionResult(
                    final_text=cur_text,
                    final_model=cur_model,
                    final_source=cur_source,
                    initial_verification=init_ver,
                    final_verification=cur_ver,
                    recovery_action=decision.action,
                    recovery_reason=decision.reason,
                    attempts=attempts,
                    model_switches_during_recovery=switches,
                    total_generated_tokens=budget.tokens_used,
                    budget_exhaustion_reason=budget_exhaustion,
                    final_inference_response=cur_inf,
                )

            if decision.action == "return_unverified":
                return RecoveryExecutionResult(
                    final_text=cur_text,
                    final_model=cur_model,
                    final_source=cur_source,
                    initial_verification=init_ver,
                    final_verification=cur_ver,
                    recovery_action="return_unverified",
                    recovery_reason=decision.reason,
                    attempts=attempts,
                    model_switches_during_recovery=switches,
                    total_generated_tokens=budget.tokens_used,
                    budget_exhaustion_reason=budget_exhaustion,
                    final_inference_response=cur_inf,
                )

            if decision.action == "return_deterministic_solver":
                solver_ans = str(cur_ver.deterministic_answer)
                return RecoveryExecutionResult(
                    final_text=solver_ans,
                    final_model="deterministic_solver",
                    final_source="deterministic_solver",
                    initial_verification=init_ver,
                    final_verification=cur_ver,
                    recovery_action="return_deterministic_solver",
                    recovery_reason=decision.reason,
                    attempts=attempts,
                    model_switches_during_recovery=switches,
                    total_generated_tokens=budget.tokens_used,
                    budget_exhaustion_reason=budget_exhaustion,
                    final_inference_response=cur_inf,
                )

            if decision.action == "abstain":
                return RecoveryExecutionResult(
                    final_text="",
                    final_model=cur_model,
                    final_source="abstained",
                    initial_verification=init_ver,
                    final_verification=cur_ver,
                    recovery_action="abstain",
                    recovery_reason=decision.reason,
                    attempts=attempts,
                    abstained=True,
                    abstention_reason=decision.abstain_reason or "verification_abstained",
                    model_switches_during_recovery=switches,
                    total_generated_tokens=budget.tokens_used,
                    budget_exhaustion_reason=budget_exhaustion,
                    final_inference_response=cur_inf,
                )

            # Recovery execution path: retry_same_model or escalate_model
            ok_budget, err_budget = budget.can_attempt(min_seconds=0.3)
            if not ok_budget or decision.target_model is None:
                budget_exhaustion = err_budget
                break

            target = decision.target_model
            rem_tokens = budget.next_token_limit(
                verification_ctx_template.max_output_tokens or 128
            )
            corr_query, tpl_id = build_corrective_prompt(
                original_query=original_query,
                verification=cur_ver,
                required_fields=verification_ctx_template.required_fields,
                max_tokens_hint=rem_tokens,
            )
            action_sig = corrective_action_signature(target, decision.action, corr_query)
            if action_sig in executed_sigs or action_sig in budget.executed_signatures:
                budget_exhaustion = "duplicate_recovery_action_prevented"
                break
            executed_sigs.add(action_sig)
            executed_sigs.add(f"{decision.action}:{target}:{','.join(cur_ver.failure_categories)}")
            executed_sigs.add(f"escalate_model:{target}")
            budget.executed_signatures.add(action_sig)

            t_rec0 = time.perf_counter()
            attempt_out = execute_attempt_fn(target, corr_query, rem_tokens)
            rec_elapsed = (time.perf_counter() - t_rec0) * 1000.0
            budget.recovery_ms_used += rec_elapsed
            budget.attempts_used += 1
            if target != cur_model and attempt_out.get("switched_model", target != cur_model):
                budget.transitions_used += 1
                switches += 1

            tok_out = int(attempt_out.get("generated_tokens") or 0)
            budget.tokens_used += tok_out

            if not attempt_out.get("completed", False):
                attempts.append(
                    AttemptTelemetry(
                        attempt_index=budget.attempts_used,
                        model_id=target,
                        action_type=decision.action,
                        prompt_template_id=tpl_id,
                        completed=False,
                        latency_ms=float(attempt_out.get("latency_ms") or rec_elapsed),
                        generated_tokens=tok_out,
                        error_type=attempt_out.get("error_type") or "RecoveryAttemptFailed",
                    )
                )
                budget_exhaustion = str(attempt_out.get("error_type") or "recovery_execution_failed")
                # Keep best earlier output cleanly rather than losing valid initial text!
                break

            new_text = str(attempt_out.get("text") or "")
            ver_ctx = verification_ctx_template.model_copy(
                update={
                    "query": original_query,
                    "response_text": new_text,
                    "done_reason": attempt_out.get("done_reason"),
                    "predicted_confidence": predicted_probabilities.get(target),
                }
            )
            t_v1 = time.perf_counter()
            new_ver = self.verification_engine.verify(
                ver_ctx, mode_override=self.recovery_policy.profile.verification_mode
            )
            budget.verification_ms_used += (time.perf_counter() - t_v1) * 1000.0

            attempts.append(
                AttemptTelemetry(
                    attempt_index=budget.attempts_used,
                    model_id=target,
                    action_type=decision.action,
                    prompt_template_id=tpl_id,
                    completed=True,
                    latency_ms=float(attempt_out.get("latency_ms") or rec_elapsed),
                    generated_tokens=tok_out,
                    verification_status=new_ver.status,
                    verification_scope=new_ver.scope,
                    failure_categories=list(new_ver.failure_categories),
                    response_text=new_text,
                )
            )

            # Accept improved state cleanly; don't overwrite valid format with corrupted output
            if (
                new_ver.status == "VERIFIED"
                or (cur_ver.status == "INVALID" and new_ver.status != "INVALID")
                or (new_ver.format_valid is True and cur_ver.format_valid is False)
                or decision.action == "escalate_model"
            ):
                cur_text = new_text
                cur_model = target
                cur_ver = new_ver
                cur_inf = attempt_out.get("inf_response")
                cur_source = "llm_fallback" if decision.action == "escalate_model" else "llm_retry"

        if (
            cur_ver.status == "INVALID"
            and cur_ver.deterministic_answer is not None
            and self.recovery_policy.profile.allow_deterministic_solver_fallback
        ):
            return RecoveryExecutionResult(
                final_text=str(cur_ver.deterministic_answer),
                final_model="deterministic_solver",
                final_source="deterministic_solver",
                initial_verification=init_ver,
                final_verification=cur_ver,
                recovery_action="return_deterministic_solver",
                recovery_reason="Recovery attempts did not resolve INVALID arithmetic; fell back to explicit deterministic solver.",
                attempts=attempts,
                model_switches_during_recovery=switches,
                total_generated_tokens=budget.tokens_used,
                budget_exhaustion_reason=budget_exhaustion,
                final_inference_response=cur_inf,
            )

        if cur_ver.status == "INVALID" and self.recovery_policy.profile.abstain_on_persistent_invalid:
            return RecoveryExecutionResult(
                final_text="",
                final_model=cur_model,
                final_source="abstained",
                initial_verification=init_ver,
                final_verification=cur_ver,
                recovery_action="abstain",
                recovery_reason="Persistent INVALID response after bounded recovery under reliable profile.",
                attempts=attempts,
                abstained=True,
                abstention_reason="persistent_verification_failure",
                model_switches_during_recovery=switches,
                total_generated_tokens=budget.tokens_used,
                budget_exhaustion_reason=budget_exhaustion,
                final_inference_response=cur_inf,
            )

        return RecoveryExecutionResult(
            final_text=cur_text,
            final_model=cur_model,
            final_source=cur_source,
            initial_verification=init_ver,
            final_verification=cur_ver,
            recovery_action=last_decision.action,
            recovery_reason=last_decision.reason,
            attempts=attempts,
            model_switches_during_recovery=switches,
            total_generated_tokens=budget.tokens_used,
            budget_exhaustion_reason=budget_exhaustion,
            final_inference_response=cur_inf,
        )
