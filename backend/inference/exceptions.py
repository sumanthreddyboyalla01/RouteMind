"""Domain exceptions for RouteMind local inference engines."""

from __future__ import annotations


class InferenceError(Exception):
    """Base exception for all inference-related failures."""


class RuntimeConnectionError(InferenceError):
    """Raised when the local inference runtime cannot be reached."""


class InferenceTimeoutError(InferenceError):
    """Raised when connection or generation exceeds configured timeout."""


class ModelNotFoundError(InferenceError):
    """Raised when a requested model is not installed in the local runtime."""


class ModelLoadError(InferenceError):
    """Raised when loading or unloading a model fails."""


class InvalidInferenceResponseError(InferenceError):
    """Raised when the inference runtime returns a malformed or invalid payload."""
