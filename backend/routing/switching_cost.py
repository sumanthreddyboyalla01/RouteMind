"""Switching-cost estimation and hysteresis accounting without double-counting latency."""

from __future__ import annotations

import math
from typing import Optional

from pydantic import BaseModel


class SwitchingCostConfig(BaseModel):
    """Parameters governing live execution-overhead estimation and swap hysteresis."""

    latency_weight: float = 0.20
    memory_weight: float = 0.10
    churn_weight: float = 0.08
    log_total_latency_min: float = 5.0
    log_total_latency_max: float = 11.0
    memory_min_mb: float = 400.0
    memory_max_mb: float = 2500.0
    hysteresis_max_ms: float = 500.0
    # Keep switch_overhead_ms inside total_latency only; use churn_weight solely for hysteresis swap penalty
    # so switching load time is never counted twice.


class SwitchingCostBreakdown(BaseModel):
    """Transparent breakdown of predicted end-to-end execution latency and multi-objective utility."""

    model_id: str
    is_resident: bool
    queue_delay_ms: float
    feature_extraction_ms: float
    routing_decision_ms: float
    model_transition_ms: float
    expected_generation_latency_ms: float
    estimated_total_latency_ms: float
    hysteresis_penalty_ms: float
    norm_total_latency: float
    norm_memory_demand: float
    norm_churn_penalty: float
    utility_score: float


def compute_switching_aware_utility(
    model_id: str,
    p_correct_calibrated: float,
    expected_generation_latency_ms: float,
    predicted_memory_mb: float,
    is_resident: bool,
    model_transition_ms: float,
    hysteresis_penalty_ms: float,
    queue_delay_ms: float = 0.0,
    feature_extraction_ms: float = 0.0,
    routing_decision_ms: float = 0.0,
    config: Optional[SwitchingCostConfig] = None,
) -> SwitchingCostBreakdown:
    """Estimate end-to-end live latency & utility without double-counting model-load overhead."""
    cfg = config or SwitchingCostConfig()
    total_lat_ms = (
        max(0.0, float(queue_delay_ms))
        + max(0.0, float(feature_extraction_ms))
        + max(0.0, float(routing_decision_ms))
        + max(0.0, float(model_transition_ms))
        + max(0.0, float(expected_generation_latency_ms))
    )
    log_tot = math.log1p(total_lat_ms)
    lat_span = max(1e-6, cfg.log_total_latency_max - cfg.log_total_latency_min)
    norm_lat = max(0.0, min(1.5, (log_tot - cfg.log_total_latency_min) / lat_span))

    mem_span = max(1.0, cfg.memory_max_mb - cfg.memory_min_mb)
    norm_mem = max(0.0, min(1.5, (float(predicted_memory_mb) - cfg.memory_min_mb) / mem_span))

    hyst_span = max(1.0, cfg.hysteresis_max_ms)
    norm_churn = max(0.0, min(1.5, float(hysteresis_penalty_ms) / hyst_span))

    utility = (
        float(p_correct_calibrated)
        - cfg.latency_weight * norm_lat
        - cfg.memory_weight * norm_mem
        - cfg.churn_weight * norm_churn
    )
    return SwitchingCostBreakdown(
        model_id=model_id,
        is_resident=is_resident,
        queue_delay_ms=float(queue_delay_ms),
        feature_extraction_ms=float(feature_extraction_ms),
        routing_decision_ms=float(routing_decision_ms),
        model_transition_ms=float(model_transition_ms),
        expected_generation_latency_ms=float(expected_generation_latency_ms),
        estimated_total_latency_ms=total_lat_ms,
        hysteresis_penalty_ms=float(hysteresis_penalty_ms),
        norm_total_latency=norm_lat,
        norm_memory_demand=norm_mem,
        norm_churn_penalty=norm_churn,
        utility_score=utility,
    )
