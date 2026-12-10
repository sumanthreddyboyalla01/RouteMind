"""Local inference abstraction and Ollama runtime client."""

from backend.inference.base import (
    BaseInferenceEngine,
    GenerationConfig,
    InferenceMetrics,
    InferenceRequest,
    InferenceResponse,
    ModelInfo,
    RunningModelInfo,
    StreamChunk,
)
from backend.inference.exceptions import (
    InferenceError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelLoadError,
    ModelNotFoundError,
    RuntimeConnectionError,
)
from backend.inference.ollama_client import OllamaInferenceEngine, parse_ollama_metrics

__all__ = [
    "BaseInferenceEngine",
    "GenerationConfig",
    "InferenceError",
    "InferenceMetrics",
    "InferenceRequest",
    "InferenceResponse",
    "InferenceTimeoutError",
    "InvalidInferenceResponseError",
    "ModelInfo",
    "ModelLoadError",
    "ModelNotFoundError",
    "OllamaInferenceEngine",
    "RunningModelInfo",
    "RuntimeConnectionError",
    "StreamChunk",
    "parse_ollama_metrics",
]
