"""Typed configuration settings for RouteMind Phase 1."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class InferenceSettings(BaseModel):
    """Configuration for local LLM inference runtimes."""

    ollama_base_url: str = Field(
        default_factory=lambda: os.environ.get("ROUTEMIND_OLLAMA_URL", "http://127.0.0.1:11434")
    )
    connect_timeout_s: float = Field(default=10.0, gt=0.0)
    inference_timeout_s: float = Field(default=120.0, gt=0.0)
    default_num_ctx: int = Field(default=2048, ge=128)
    default_num_predict: int = Field(default=256, ge=1)
    default_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    default_keep_alive: str = Field(default="5m")
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_backoff_s: float = Field(default=1.0, ge=0.0)


class MonitoringSettings(BaseModel):
    """Configuration for hardware resource monitoring."""

    sample_interval_ms: float = Field(default=200.0, ge=25.0)
    enable_nvidia_smi: bool = Field(default=True)
    nvidia_smi_timeout_s: float = Field(default=3.0, gt=0.0)


class ResourceSafetySettings(BaseModel):
    """Configurable memory and hardware safety thresholds."""

    min_available_ram_mb: float = Field(default=2048.0, ge=0.0)
    min_available_ram_loaded_mb: float = Field(default=1024.0, ge=0.0)
    max_ram_percent: float = Field(default=90.0, gt=0.0, le=100.0)
    critical_ram_percent: float = Field(default=95.0, gt=0.0, le=100.0)
    sustained_pressure_samples: int = Field(default=3, ge=1)
    safety_margin_mb: float = Field(default=512.0, ge=0.0)
    abort_on_critical_pressure: bool = Field(default=True)


class RouteMindSettings(BaseModel):
    """Top-level RouteMind configuration."""

    project_root: Path = Field(default_factory=_default_project_root)
    default_dataset_path: Path = Field(
        default_factory=lambda: _default_project_root() / "datasets" / "benchmarks" / "dev_v1.jsonl"
    )
    default_processed_dir: Path = Field(
        default_factory=lambda: _default_project_root() / "datasets" / "processed"
    )
    default_results_dir: Path = Field(
        default_factory=lambda: _default_project_root() / "results"
    )
    inference: InferenceSettings = Field(default_factory=InferenceSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    safety: ResourceSafetySettings = Field(default_factory=ResourceSafetySettings)


def get_settings() -> RouteMindSettings:
    """Construct default RouteMind settings."""
    return RouteMindSettings()
