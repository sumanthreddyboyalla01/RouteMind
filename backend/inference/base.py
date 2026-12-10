"""Abstract interfaces and structured schemas for local inference engines."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional
from pydantic import BaseModel, Field


class GenerationConfig(BaseModel):
    """Generation hyperparameters for local LLM execution."""

    num_ctx: int = Field(default=2048, ge=128)
    num_predict: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    seed: Optional[int] = None
    stop: Optional[list[str]] = None
    keep_alive: Optional[str | int] = Field(default="5m")
    think: Optional[bool] = None


class InferenceRequest(BaseModel):
    """Normalized request passed to any local inference engine."""

    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    model: str
    prompt: str
    system: Optional[str] = None
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    stream: bool = False


class ModelInfo(BaseModel):
    """Metadata describing an installed local model."""

    name: str
    size_bytes: Optional[int] = None
    parameter_size: Optional[str] = None
    quantization_level: Optional[str] = None
    family: Optional[str] = None
    context_length: Optional[int] = None
    capabilities: list[str] = Field(default_factory=list)
    digest: Optional[str] = None


class RunningModelInfo(BaseModel):
    """Metadata describing a model currently loaded in memory."""

    name: str
    size_bytes: Optional[int] = None
    size_vram_bytes: Optional[int] = None
    context_length: Optional[int] = None
    expires_at: Optional[str] = None


class InferenceMetrics(BaseModel):
    """Timing and token-throughput metrics captured during inference.

    Unsupported or unavailable timing metrics are explicitly preserved as None
    rather than coerced to zero.
    """

    total_duration_ms: Optional[float] = None
    load_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration_ms: Optional[float] = None
    eval_count: Optional[int] = None
    eval_duration_ms: Optional[float] = None
    tokens_per_second: Optional[float] = None
    prompt_tokens_per_second: Optional[float] = None
    end_to_end_latency_ms: float
    attempt_latency_ms: Optional[float] = None
    time_to_first_token_ms: Optional[float] = None
    was_model_loaded_before: Optional[bool] = None
    is_cold_start: Optional[bool] = None
    attempts: int = 1


class InferenceResponse(BaseModel):
    """Structured inference response returned by a local inference engine."""

    request_id: str
    model: str
    runtime: str
    runtime_version: Optional[str] = None
    success: bool
    text: str = ""
    thinking_text: Optional[str] = None
    done_reason: Optional[str] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    metrics: InferenceMetrics
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class StreamChunk(BaseModel):
    """Single streaming token chunk emitted during streaming generation."""

    delta_text: str = ""
    delta_thinking: Optional[str] = None
    done: bool = False
    elapsed_ms: float


class BaseInferenceEngine(ABC):
    """Runtime-agnostic interface for local LLM inference backends."""

    @property
    @abstractmethod
    def runtime_name(self) -> str:
        """Return the identifier of this runtime (e.g., 'ollama', 'llama_cpp')."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the local inference runtime is reachable and responsive."""

    @abstractmethod
    def get_runtime_version(self) -> Optional[str]:
        """Return the runtime version string if supported, else None."""

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """Discover locally available models."""

    @abstractmethod
    def get_running_models(self) -> list[RunningModelInfo]:
        """List models currently loaded into RAM/VRAM."""

    @abstractmethod
    def is_model_available(self, model_name: str) -> bool:
        """Check whether the requested model is installed locally."""

    def get_model_info(self, model_name: str) -> Optional[ModelInfo]:
        """Return metadata for a specific model if available."""
        for model in self.list_models():
            if model.name == model_name:
                return model
        return None

    def cancel_active_request(self) -> bool:
        """Request cancellation of an in-flight inference call if supported."""
        return False

    @abstractmethod
    def load_model(
        self,
        model_name: str,
        num_ctx: int = 2048,
        keep_alive: str | int = "5m",
    ) -> dict[str, Any]:
        """Preload a model into memory and return runtime load metadata."""

    @abstractmethod
    def unload_model(self, model_name: str) -> bool:
        """Unload a model from memory. Returns True if unloaded or already absent."""

    @abstractmethod
    def generate(
        self,
        request: InferenceRequest,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
    ) -> InferenceResponse:
        """Execute text generation and return a structured InferenceResponse."""

    def close(self) -> None:
        """Release underlying HTTP/client resources."""

    def __enter__(self) -> BaseInferenceEngine:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
