"""Structured request schema and input validation for live RouteMind inference."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from backend.verification.constraints import validate_constraints_dict
from backend.verification.structured_json import validate_json_schema_spec


VALID_LIVE_POLICIES: frozenset[str] = frozenset(
    {
        "quality_first",
        "latency_first",
        "memory_first",
        "balanced",
        "confidence_abstention",
        "switching_aware",
        "always_0.5b",
        "always_1.5b",
        "query_length_heuristic",
        "resource_aware_heuristic",
        # Phase 5 adaptive, verification, residency-aware fallback, and cached policies
        "verified",
        "adaptive",
        "resident_first",
        "small_first_verified",
        "small_first_fallback",
        "neural_verified",
        "neural_residency_fallback",
        "verification_deterministic",
        "cache_enabled_adaptive",
        # Phase 7 margin-gated residency & zero-switch retry policies
        "switching_aware_v2",
        "small_first_same_retry",
    }
)


class OrchestrationRequest(BaseModel):
    """Validated user or benchmark inference request entering InferenceOrchestrator."""

    request_id: str = Field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    query: str
    system_prompt: Optional[str] = None
    policy: str = "balanced"
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    queue_timeout_seconds: Optional[float] = Field(default=None, gt=0.0)
    max_output_tokens: int = Field(default=128, ge=1, le=2048)
    num_ctx: int = Field(default=1024, ge=128, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: Optional[int] = 42
    stream: bool = False
    priority: int = Field(default=0, ge=-10, le=10)
    candidates: Optional[list[str]] = None
    confidence_threshold_override: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    allow_abstention: Optional[bool] = None
    keep_alive: str | int = "5m"
    use_embedding_cache: bool = True
    # Phase 5 verification, recovery budget, and response caching controls
    source_text: Optional[str] = None
    conversation_context: Optional[str] = None
    verification_mode: Literal["none", "advisory", "verified", "strict"] = "none"
    recovery_profile: Literal["fast", "balanced", "reliable", "memory_constrained"] = "balanced"
    max_attempts: int = Field(default=2, ge=1, le=3)
    max_model_transitions: int = Field(default=1, ge=0, le=2)
    total_output_token_budget: Optional[int] = Field(default=None, ge=1, le=4096)
    use_exact_response_cache: Optional[bool] = None
    use_semantic_response_cache: Optional[bool] = None
    persist_response_cache: Optional[bool] = None
    namespace: str = "default"
    expected_json_schema: Optional[dict[str, Any]] = None
    required_fields: list[str] = Field(default_factory=list)
    allowed_labels: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)

    @field_validator("constraints")
    @classmethod
    def _val_constraints(cls, v: dict[str, Any]) -> dict[str, Any]:
        return validate_constraints_dict(v)

    @field_validator("expected_json_schema")
    @classmethod
    def _val_json_schema(cls, v: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if v is not None:
            validate_json_schema_spec(v)
        return v

    @field_validator("policy")
    @classmethod
    def _validate_policy(cls, val: str) -> str:
        norm = (val or "").strip().lower().replace("-", "_")
        if norm not in VALID_LIVE_POLICIES:
            raise ValueError(
                f"Unsupported routing policy '{val}'. Valid choices: {sorted(VALID_LIVE_POLICIES)}"
            )
        return norm

    @field_validator("query")
    @classmethod
    def _validate_non_empty_query(cls, val: str) -> str:
        if not val or not val.strip():
            raise ValueError("Input query must be non-empty.")
        if len(val) > 32_768:
            raise ValueError("Input query exceeds maximum 32,768 characters.")
        return val
