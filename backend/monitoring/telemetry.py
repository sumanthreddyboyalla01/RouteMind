"""Privacy-conscious local per-request telemetry logging for RouteMind."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from backend.orchestration.requests import OrchestrationRequest
from backend.orchestration.responses import OrchestrationResponse


class LiveTelemetryRecord(BaseModel):
    """Structured telemetry record omitting raw prompts/responses unless explicitly opted in."""

    request_id: str
    timestamp_utc: str
    query_sha256: str
    query_chars: int
    policy_name: str
    routing_backend: str
    router_artifact_version: Optional[str] = None
    degraded_reason: Optional[str] = None
    selected_candidate: Optional[str] = None
    excluded_candidates: dict[str, str] = Field(default_factory=dict)
    candidate_selection_scores: list[dict[str, Any]] = Field(default_factory=list)
    feature_extraction_ms: Optional[float] = None
    embedding_cache_status: Optional[str] = None
    queue_wait_ms: Optional[float] = None
    routing_decision_ms: Optional[float] = None
    routing_overhead_ms: Optional[float] = None
    model_load_ms: Optional[float] = None
    model_switch_ms: Optional[float] = None
    time_to_first_token_ms: Optional[float] = None
    generation_duration_ms: Optional[float] = None
    inference_runtime_ms: Optional[float] = None
    total_user_latency_ms: float
    actual_prompt_tokens: Optional[int] = None
    actual_generated_tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None
    pre_inference_available_ram_mb: Optional[float] = None
    sampled_peak_system_ram_mb: Optional[float] = None
    sampled_peak_process_tree_private_mb: Optional[float] = None
    embedding_memory_delta_mb: Optional[float] = None
    resource_guard_events: list[str] = Field(default_factory=list)
    outcome_status: str
    abstention_reason: Optional[str] = None
    error_type: Optional[str] = None
    # Phase 5 request-level verification, recovery, and response caching fields
    initial_selected_model: Optional[str] = None
    final_selected_model: Optional[str] = None
    final_source: Optional[str] = None
    attempt_count: Optional[int] = None
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    recovery_action: Optional[str] = None
    recovery_reason: Optional[str] = None
    initial_verification: Optional[dict[str, Any]] = None
    final_verification: Optional[dict[str, Any]] = None
    verification_scope: Optional[str] = None
    verification_duration_ms: Optional[float] = None
    response_cache_lookup_ms: Optional[float] = None
    response_cache_status: Optional[str] = None
    cache_rejection_reasons: list[str] = Field(default_factory=list)
    cache_admission_status: Optional[str] = None
    total_model_switches: Optional[int] = None
    total_generated_tokens_all_attempts: Optional[int] = None
    budget_exhaustion_reason: Optional[str] = None
    # Explicit opt-in only; None by default to preserve user privacy
    opt_in_query_text: Optional[str] = None
    opt_in_response_text: Optional[str] = None


_REDACTED_TEXT = "[REDACTED_DEFAULT_PRIVACY]"
_SENSITIVE_TELEMETRY_KEYS = frozenset(
    {
        "opt_in_query_text",
        "opt_in_response_text",
        "evidence",
        "details",
        "deterministic_answer",
        "matched",
        "ungrounded",
        "conflicting_codes",
        "expected_for_field",
        "parsed_keys",
        "prompt",
        "response_text",
        "source_text",
        "system_prompt",
        "conversation_context",
        "raw_text",
    }
)


def sanitize_telemetry_structure(val: Any) -> Any:
    """Recursively strip nested user content, extraction values, and verifier evidence."""
    if isinstance(val, dict):
        cleaned: dict[str, Any] = {}
        for k, v in val.items():
            if str(k) in _SENSITIVE_TELEMETRY_KEYS:
                continue
            cleaned[k] = sanitize_telemetry_structure(v)
        return cleaned
    if isinstance(val, list):
        return [sanitize_telemetry_structure(x) for x in val]
    return val


def _sanitize_recovery_reason(reason: Optional[str]) -> Optional[str]:
    if not reason:
        return reason
    # Strip parenthetical constraint/evidence details that might echo user text cleanly
    head = reason.split("(", 1)[0].strip()
    return head[:120] if head else "recovery_applied"


class LiveTelemetryLogger:
    """Appends structured JSONL live request telemetry atomically and thread-safely."""

    def __init__(
        self,
        log_path: Path = Path("results/live_telemetry.jsonl"),
        log_content: bool = False,
        max_log_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_content = bool(log_content)
        self.max_log_bytes = max(65_536, int(max_log_bytes))
        self._lock = threading.Lock()

    def build_record(
        self,
        request: OrchestrationRequest,
        response: OrchestrationResponse,
    ) -> LiveTelemetryRecord:
        q_hash = hashlib.sha256(request.query.encode("utf-8")).hexdigest()[:16]
        scores = [
            {
                k: v
                for k, v in ev.items()
                if k
                in (
                    "model_id",
                    "feasible",
                    "p_correct_calibrated",
                    "pred_latency_ms",
                    "pred_memory_mb",
                    "utility_score",
                    "estimated_total_latency_ms",
                    "model_transition_ms",
                )
            }
            for ev in response.candidate_evaluations
        ]
        return LiveTelemetryRecord(
            request_id=response.request_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            query_sha256=q_hash,
            query_chars=len(request.query),
            policy_name=response.policy_name,
            routing_backend=response.routing_backend,
            router_artifact_version=response.router_artifact_version,
            degraded_reason=response.degraded_reason,
            selected_candidate=response.selected_model,
            excluded_candidates=response.excluded_candidates,
            candidate_selection_scores=scores,
            feature_extraction_ms=response.timing.feature_extraction_ms,
            embedding_cache_status=response.embedding_cache_status,
            queue_wait_ms=response.timing.queue_wait_ms,
            routing_decision_ms=response.timing.routing_decision_ms,
            routing_overhead_ms=response.timing.routing_overhead_ms,
            model_load_ms=response.timing.model_load_ms,
            model_switch_ms=response.timing.model_switch_ms,
            time_to_first_token_ms=response.timing.time_to_first_token_ms,
            generation_duration_ms=response.timing.generation_duration_ms,
            inference_runtime_ms=response.timing.inference_runtime_ms,
            total_user_latency_ms=response.timing.total_user_latency_ms,
            actual_prompt_tokens=response.actual_prompt_tokens,
            actual_generated_tokens=response.actual_generated_tokens,
            tokens_per_second=response.tokens_per_second,
            pre_inference_available_ram_mb=response.actual_resources.pre_inference_available_ram_mb,
            sampled_peak_system_ram_mb=response.actual_resources.sampled_peak_system_ram_mb,
            sampled_peak_process_tree_private_mb=response.actual_resources.sampled_peak_process_tree_private_mb,
            embedding_memory_delta_mb=response.actual_resources.embedding_memory_delta_mb,
            resource_guard_events=response.actual_resources.resource_guard_events,
            outcome_status=response.status,
            abstention_reason=response.abstention_reason,
            error_type=response.error_type,
            initial_selected_model=response.initial_selected_model or response.selected_model,
            final_selected_model=response.selected_model,
            final_source=response.final_source,
            attempt_count=response.attempt_count,
            attempts=(response.attempts if self.log_content else sanitize_telemetry_structure(response.attempts)),
            recovery_action=response.recovery_action,
            recovery_reason=(
                response.recovery_reason
                if self.log_content
                else _sanitize_recovery_reason(response.recovery_reason)
            ),
            initial_verification=(
                response.initial_verification
                if self.log_content
                else sanitize_telemetry_structure(response.initial_verification)
            ),
            final_verification=(
                response.final_verification
                if self.log_content
                else sanitize_telemetry_structure(response.final_verification)
            ),
            verification_scope=(
                (response.final_verification or {}).get("scope")
                if response.final_verification
                else None
            ),
            verification_duration_ms=response.timing.verification_duration_ms,
            response_cache_lookup_ms=response.timing.response_cache_lookup_ms,
            response_cache_status=response.response_cache_status,
            cache_rejection_reasons=response.cache_rejection_reasons,
            cache_admission_status=response.cache_admission_status,
            total_model_switches=response.total_model_switches,
            total_generated_tokens_all_attempts=response.total_generated_tokens_all_attempts,
            budget_exhaustion_reason=response.budget_exhaustion_reason,
            opt_in_query_text=request.query if self.log_content else None,
            opt_in_response_text=response.text if self.log_content else None,
        )

    def _rotate_if_oversized_locked(self) -> None:
        try:
            if self.log_path.exists() and self.log_path.stat().st_size >= self.max_log_bytes:
                rotated = self.log_path.with_suffix(".jsonl.1")
                if rotated.exists():
                    rotated.unlink()
                self.log_path.replace(rotated)
        except OSError:
            pass

    def log(
        self,
        request: OrchestrationRequest,
        response: OrchestrationResponse,
    ) -> LiveTelemetryRecord:
        record = self.build_record(request, response)
        line = record.model_dump_json() + "\n"
        with self._lock:
            self._rotate_if_oversized_locked()
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
        return record
