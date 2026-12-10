"""Structured live inference orchestration response schemas."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

ExecutionStatus = Literal[
    "completed",
    "abstained",
    "cancelled",
    "partial_cancelled",
    "timeout",
    "partial_timeout",
    "queue_rejected",
    "resource_blocked",
    "failed",
]


class TimingBreakdown(BaseModel):
    """Separated orchestration, inference, and user-perceived durations (in ms).

    Unavailable timings stay None rather than 0.0.
    Note: `routing_overhead_ms` (feature_extraction + embedding + router forward + policy)
    happens sequentially before queueing; `model_switch_ms` (unload + load if needed) occurs
    before `inference_runtime_ms` (generation); `total_user_latency_ms` spans admission
    through completion.
    """

    feature_extraction_ms: Optional[float] = None
    embedding_lookup_ms: Optional[float] = None
    routing_decision_ms: Optional[float] = None
    routing_overhead_ms: Optional[float] = None
    queue_wait_ms: Optional[float] = None
    model_switch_ms: Optional[float] = None
    model_load_ms: Optional[float] = None
    time_to_first_token_ms: Optional[float] = None
    generation_duration_ms: Optional[float] = None
    inference_runtime_ms: Optional[float] = None
    response_cache_lookup_ms: Optional[float] = None
    verification_duration_ms: Optional[float] = None
    recovery_duration_ms: Optional[float] = None
    time_to_first_provisional_token_ms: Optional[float] = None
    time_to_verified_answer_ms: Optional[float] = None
    total_user_latency_ms: float
    timing_overlap_note: str = (
        "Routing overhead runs before queue wait; model_load_ms reported by Ollama may overlap "
        "model_switch_ms measured around load transitions and is not summed separately into total_user_latency_ms."
    )


class ResourceMeasurements(BaseModel):
    """Observed hardware & memory telemetry around live request execution."""

    pre_inference_available_ram_mb: Optional[float] = None
    pre_inference_ram_percent: Optional[float] = None
    sampled_peak_system_ram_mb: Optional[float] = None
    sampled_peak_system_ram_percent: Optional[float] = None
    sampled_peak_process_tree_rss_mb: Optional[float] = None
    sampled_peak_process_tree_private_mb: Optional[float] = None
    embedding_memory_delta_mb: Optional[float] = None
    hardware_measurement_type: str = "sampled_peak"
    resource_guard_events: list[str] = Field(default_factory=list)


class OrchestrationResponse(BaseModel):
    """Complete structured outcome returned by InferenceOrchestrator."""

    request_id: str
    status: ExecutionStatus
    text: str = ""
    thinking_text: Optional[str] = None
    done_reason: Optional[str] = None
    selected_model: Optional[str] = None
    policy_name: str
    routing_backend: str = "unknown"
    router_artifact_version: Optional[str] = None
    degraded_reason: Optional[str] = None
    predicted_correctness_probability: Optional[float] = None
    prediction_only_note: str = (
        "predicted_correctness_probability is an estimated score, NOT verified answer correctness."
    )
    predicted_latency_ms: Optional[float] = None
    predicted_memory_mb: Optional[float] = None
    selection_reason: str = ""
    abstention_reason: Optional[str] = None
    excluded_candidates: dict[str, str] = Field(default_factory=dict)
    candidate_evaluations: list[dict[str, Any]] = Field(default_factory=list)
    embedding_cache_status: Optional[str] = None
    model_switched: bool = False
    is_cold_start: Optional[bool] = None
    actual_prompt_tokens: Optional[int] = None
    actual_generated_tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None
    timing: TimingBreakdown
    actual_resources: ResourceMeasurements = Field(default_factory=ResourceMeasurements)
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    # Phase 5 adaptive verification, bounded recovery, and response cache provenance
    initial_selected_model: Optional[str] = None
    final_source: str = "llm_initial"
    attempt_count: int = 1
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    recovery_action: Optional[str] = None
    recovery_reason: Optional[str] = None
    initial_verification: Optional[dict[str, Any]] = None
    final_verification: Optional[dict[str, Any]] = None
    response_cache_status: str = "bypassed"
    cache_rejection_reasons: list[str] = Field(default_factory=list)
    cache_admission_status: Optional[str] = None
    total_model_switches: int = 0
    total_generated_tokens_all_attempts: int = 0
    budget_exhaustion_reason: Optional[str] = None
