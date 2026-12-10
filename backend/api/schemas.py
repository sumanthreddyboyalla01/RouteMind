"""Validated Pydantic schemas for RouteMind API endpoints."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from backend.orchestration.requests import VALID_LIVE_POLICIES
from backend.verification.constraints import validate_constraints_dict
from backend.verification.structured_json import validate_json_schema_spec

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_.\-:]+$")


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=16_384)
    policy: str = "switching_aware"
    recovery_profile: Literal["fast", "balanced", "reliable", "memory_constrained"] = "balanced"
    max_attempts: int = Field(default=2, ge=1, le=3)
    max_model_transitions: int = Field(default=1, ge=0, le=2)
    timeout_seconds: float = Field(default=60.0, ge=2.0, le=180.0)
    num_ctx: int = Field(default=1024, ge=256, le=4096)
    max_output_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    verification_mode: Literal["none", "advisory", "verified", "strict"] = "verified"
    stream: bool = False
    verified_mode: bool = True
    use_exact_response_cache: bool = True
    use_semantic_response_cache: bool = False
    persist_response_cache: bool = False
    namespace: str = Field(default="web_default", min_length=1, max_length=64)
    source_text: Optional[str] = Field(default=None, max_length=16_384)
    system_prompt: Optional[str] = Field(default=None, max_length=4096)
    required_fields: list[str] = Field(default_factory=list, max_length=32)
    allowed_labels: list[str] = Field(default_factory=list, max_length=32)
    expected_json_schema: Optional[dict[str, Any]] = None
    constraints: dict[str, Any] = Field(default_factory=dict)

    @field_validator("constraints")
    @classmethod
    def _val_gen_constraints(cls, v: dict[str, Any]) -> dict[str, Any]:
        return validate_constraints_dict(v)

    @field_validator("expected_json_schema")
    @classmethod
    def _val_gen_schema(cls, v: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if v is not None:
            validate_json_schema_spec(v)
        return v

    @field_validator("policy")
    @classmethod
    def _val_policy(cls, v: str) -> str:
        norm = (v or "").strip().lower().replace("-", "_")
        if norm not in VALID_LIVE_POLICIES:
            raise ValueError(f"Unsupported policy '{v}'.")
        return norm


class ExplainRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=16_384)
    policy: str = "switching_aware"
    max_output_tokens: int = Field(default=128, ge=1, le=512)
    num_ctx: int = Field(default=1024, ge=256, le=4096)
    timeout_seconds: float = Field(default=60.0, ge=2.0, le=180.0)

    @field_validator("policy")
    @classmethod
    def _val_policy(cls, v: str) -> str:
        norm = (v or "").strip().lower().replace("-", "_")
        if norm not in VALID_LIVE_POLICIES:
            raise ValueError(f"Unsupported policy '{v}'.")
        return norm


class VerifyCheckRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=16_384)
    response_text: str = Field(..., max_length=32_768)
    source_text: Optional[str] = Field(default=None, max_length=16_384)
    mode: Literal["advisory", "verified", "strict"] = "verified"
    required_fields: list[str] = Field(default_factory=list, max_length=32)
    allowed_labels: list[str] = Field(default_factory=list, max_length=32)
    expected_json_schema: Optional[dict[str, Any]] = None
    constraints: dict[str, Any] = Field(default_factory=dict)

    @field_validator("constraints")
    @classmethod
    def _val_ver_constraints(cls, v: dict[str, Any]) -> dict[str, Any]:
        return validate_constraints_dict(v)

    @field_validator("expected_json_schema")
    @classmethod
    def _val_ver_schema(cls, v: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if v is not None:
            validate_json_schema_spec(v)
        return v


class ComparePoliciesRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8192)
    policies: list[str] = Field(..., min_length=1, max_length=4)
    max_output_tokens: int = Field(default=96, ge=8, le=256)
    timeout_seconds: float = Field(default=45.0, ge=5.0, le=120.0)
    verification_mode: Literal["none", "advisory", "verified", "strict"] = "verified"
    use_exact_response_cache: bool = False
    source_text: Optional[str] = Field(default=None, max_length=8192)

    @field_validator("policies")
    @classmethod
    def _val_pols(cls, vals: list[str]) -> list[str]:
        out: list[str] = []
        for v in vals:
            n = (v or "").strip().lower().replace("-", "_")
            if n not in VALID_LIVE_POLICIES:
                raise ValueError(f"Unsupported policy '{v}'.")
            if n not in out:
                out.append(n)
        return out


class CacheClearRequest(BaseModel):
    target: Literal["exact", "semantic", "embedding", "all"] = "all"


class AppSettingsModel(BaseModel):
    """Persisted user/UI preferences cleanly bounded away from weakening ResourceGuard."""

    default_policy: str = "switching_aware"
    default_recovery_profile: Literal["fast", "balanced", "reliable", "memory_constrained"] = "balanced"
    default_timeout_seconds: float = Field(default=60.0, ge=5.0, le=180.0)
    default_max_output_tokens: int = Field(default=128, ge=16, le=512)
    default_num_ctx: int = Field(default=1024, ge=256, le=4096)
    default_max_attempts: int = Field(default=2, ge=1, le=3)
    default_verification_mode: Literal["none", "advisory", "verified", "strict"] = "verified"
    exact_cache_enabled: bool = True
    semantic_cache_enabled: bool = False
    persist_response_cache_opt_in: bool = False
    telemetry_content_opt_in: bool = False
    hardware_poll_interval_ms: int = Field(default=3000, ge=1500, le=30_000)
    theme: Literal["dark", "light"] = "dark"

    @field_validator("default_policy")
    @classmethod
    def _val_def_policy(cls, v: str) -> str:
        norm = (v or "").strip().lower().replace("-", "_")
        if norm not in VALID_LIVE_POLICIES:
            raise ValueError(f"Unsupported default_policy '{v}'.")
        return norm


class SettingsPatchRequest(BaseModel):
    default_policy: Optional[str] = None
    default_recovery_profile: Optional[Literal["fast", "balanced", "reliable", "memory_constrained"]] = None
    default_timeout_seconds: Optional[float] = Field(default=None, ge=5.0, le=180.0)
    default_max_output_tokens: Optional[int] = Field(default=None, ge=16, le=512)
    default_num_ctx: Optional[int] = Field(default=None, ge=256, le=4096)
    default_max_attempts: Optional[int] = Field(default=None, ge=1, le=3)
    default_verification_mode: Optional[Literal["none", "advisory", "verified", "strict"]] = None
    exact_cache_enabled: Optional[bool] = None
    semantic_cache_enabled: Optional[bool] = None
    persist_response_cache_opt_in: Optional[bool] = None
    telemetry_content_opt_in: Optional[bool] = None
    hardware_poll_interval_ms: Optional[int] = Field(default=None, ge=1500, le=30_000)
    theme: Optional[Literal["dark", "light"]] = None


def validate_safe_identifier(value: str, label: str = "identifier") -> str:
    """Reject path traversal / unsafe filesystem chars in dynamic route params."""
    if (
        not value
        or len(value) > 128
        or ".." in value
        or "/" in value
        or "\\" in value
        or not _SAFE_ID_RE.match(value)
    ):
        raise ValueError(f"Invalid {label}: contains disallowed characters.")
    return value
