"""Hardware-constrained multi-objective routing policy for RouteMind."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from backend.features.extractor import CandidateModelMetadata, HardwareContext
from backend.monitoring.hardware_profiler import HardwareSnapshot
from backend.monitoring.resource_guard import ResourceGuard, ResourceSafetyPolicy

RoutingPolicyMode = Literal[
    "quality_first",
    "latency_first",
    "memory_first",
    "balanced",
]


class RoutingPolicyConfig(BaseModel):
    """Configurable multi-objective thresholds and weights (never tuned on test split)."""

    mode: RoutingPolicyMode = "balanced"
    min_confidence_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    latency_penalty_weight: float = Field(default=0.20, ge=0.0)
    memory_penalty_weight: float = Field(default=0.10, ge=0.0)
    # Training-derived normalization scales so penalties live on [0, ~1] range
    log_latency_min: float = 5.0
    log_latency_max: float = 10.5
    memory_min_mb: float = 400.0
    memory_max_mb: float = 2500.0
    allow_fallback_below_confidence: bool = False
    safety_policy: ResourceSafetyPolicy = Field(default_factory=ResourceSafetyPolicy)


class CandidatePrediction(BaseModel):
    """Predictor output for a single (query, hardware_state, candidate_model)."""

    model_id: str
    p_correct_raw: float
    p_correct_calibrated: float
    quality_logit: Optional[float] = None
    pred_log_latency: float
    pred_latency_ms: float
    pred_memory_mb: float


class PolicyCandidateEvaluation(BaseModel):
    """Full policy evaluation of one candidate including ResourceGuard checks."""

    model_id: str
    p_correct_raw: float
    p_correct_calibrated: float
    pred_latency_ms: float
    pred_memory_mb: float
    feasible: bool
    feasibility_reason: str
    meets_confidence: bool
    utility_score: Optional[float] = None


class RoutingDecision(BaseModel):
    """Final candidate selection or abstention outcome for a query."""

    selected_model: Optional[str] = None
    abstained: bool
    abstention_reason: Optional[str] = None
    selection_reason: str
    policy_mode: RoutingPolicyMode
    candidate_evaluations: list[PolicyCandidateEvaluation] = Field(default_factory=list)
    routing_overhead_ms: Optional[float] = None


class RoutingPolicy:
    """Selects optimal hardware-feasible candidate using ResourceGuard + utility objective."""

    def __init__(self, config: Optional[RoutingPolicyConfig] = None) -> None:
        self.config = config or RoutingPolicyConfig()
        self.guard = ResourceGuard(self.config.safety_policy)

    def _effective_weights(self) -> tuple[float, float, float]:
        if self.config.mode == "quality_first":
            return 1.0, 0.02, 0.01
        if self.config.mode == "latency_first":
            return 0.45, 0.50, 0.05
        if self.config.mode == "memory_first":
            return 0.45, 0.05, 0.50
        return (
            1.0,
            float(self.config.latency_penalty_weight),
            float(self.config.memory_penalty_weight),
        )

    def _normalize_latency(self, pred_log_lat: float) -> float:
        span = max(1e-6, self.config.log_latency_max - self.config.log_latency_min)
        val = (pred_log_lat - self.config.log_latency_min) / span
        return max(0.0, min(1.5, float(val)))

    def _normalize_memory(self, pred_mem_mb: float) -> float:
        span = max(1e-6, self.config.memory_max_mb - self.config.memory_min_mb)
        val = (pred_mem_mb - self.config.memory_min_mb) / span
        return max(0.0, min(1.5, float(val)))

    def check_candidate_feasibility(
        self,
        candidate: CandidatePrediction,
        hardware_ctx: HardwareContext,
        candidate_meta: Optional[CandidateModelMetadata] = None,
    ) -> tuple[bool, str]:
        """Enforce deterministic ResourceGuard constraints (neural predictions never override)."""
        total_mb = max(1.0, float(hardware_ctx.total_ram_mb))
        avail_mb = max(0.0, float(hardware_ctx.available_ram_mb))
        used_mb = max(0.0, total_mb - avail_mb)
        used_pct = (used_mb / total_mb) * 100.0
        snapshot = HardwareSnapshot(
            timestamp_utc="pre_routing",
            cpu_percent=float(hardware_ctx.cpu_utilization_percent),
            ram_total_mb=total_mb,
            ram_available_mb=avail_mb,
            ram_used_mb=used_mb,
            ram_percent=used_pct,
        )
        is_loaded = candidate.model_id in hardware_ctx.resident_models
        est_size_mb = (
            float(candidate_meta.file_size_mb)
            if candidate_meta is not None
            else max(100.0, float(candidate.pred_memory_mb))
        )
        decision = self.guard.check_pre_inference(
            snapshot=snapshot,
            expected_model_size_bytes=int(est_size_mb * 1024 * 1024),
            model_already_loaded=is_loaded,
        )
        if not decision.allowed:
            return False, (decision.reason or f"Blocked ({decision.status})")

        # Additional safety check against predicted private RAM if unloaded
        if not is_loaded:
            needed_mb = max(est_size_mb, float(candidate.pred_memory_mb)) + self.config.safety_policy.safety_margin_mb
            if avail_mb < needed_mb:
                return (
                    False,
                    f"Available RAM ({avail_mb:.1f} MB) below predicted demand + margin ({needed_mb:.1f} MB).",
                )
        return True, (decision.reason or f"OK ({decision.status})")

    def select(
        self,
        predictions: Sequence[CandidatePrediction],
        hardware_ctx: HardwareContext,
        candidate_catalog: Optional[dict[str, CandidateModelMetadata]] = None,
    ) -> RoutingDecision:
        """Choose best feasible candidate or explicitly abstain with structured reasoning."""
        if not predictions:
            return RoutingDecision(
                selected_model=None,
                abstained=True,
                abstention_reason="no_candidates_provided",
                selection_reason="No candidate models were supplied to router.",
                policy_mode=self.config.mode,
                candidate_evaluations=[],
            )

        w_q, w_lat, w_mem = self._effective_weights()
        evals: list[PolicyCandidateEvaluation] = []
        feasible_evals: list[PolicyCandidateEvaluation] = []
        confident_feasible: list[PolicyCandidateEvaluation] = []

        for pred in predictions:
            meta = candidate_catalog.get(pred.model_id) if candidate_catalog else None
            feasible, reason = self.check_candidate_feasibility(pred, hardware_ctx, meta)
            meets_conf = pred.p_correct_calibrated >= self.config.min_confidence_threshold
            norm_lat = self._normalize_latency(pred.pred_log_latency)
            norm_mem = self._normalize_memory(pred.pred_memory_mb)
            utility = (w_q * pred.p_correct_calibrated) - (w_lat * norm_lat) - (w_mem * norm_mem)

            ev = PolicyCandidateEvaluation(
                model_id=pred.model_id,
                p_correct_raw=pred.p_correct_raw,
                p_correct_calibrated=pred.p_correct_calibrated,
                pred_latency_ms=pred.pred_latency_ms,
                pred_memory_mb=pred.pred_memory_mb,
                feasible=feasible,
                feasibility_reason=reason,
                meets_confidence=meets_conf,
                utility_score=utility if feasible else None,
            )
            evals.append(ev)
            if feasible:
                feasible_evals.append(ev)
                if meets_conf:
                    confident_feasible.append(ev)

        if not feasible_evals:
            return RoutingDecision(
                selected_model=None,
                abstained=True,
                abstention_reason="no_feasible_model",
                selection_reason="All candidate models failed ResourceGuard safety checks.",
                policy_mode=self.config.mode,
                candidate_evaluations=evals,
            )

        pool = confident_feasible
        fell_back = False
        if not pool:
            if not self.config.allow_fallback_below_confidence:
                best_feasible = max(
                    feasible_evals,
                    key=lambda e: (
                        e.p_correct_calibrated,
                        -e.pred_latency_ms,
                        -e.pred_memory_mb,
                    ),
                )
                return RoutingDecision(
                    selected_model=None,
                    abstained=True,
                    abstention_reason="low_confidence",
                    selection_reason=(
                        f"Abstained: highest calibrated confidence ({best_feasible.p_correct_calibrated:.3f} on "
                        f"{best_feasible.model_id}) below threshold {self.config.min_confidence_threshold:.2f}."
                    ),
                    policy_mode=self.config.mode,
                    candidate_evaluations=evals,
                )
            pool = feasible_evals
            fell_back = True

        # Deterministic tie-breaking: utility desc, p_correct desc, latency asc, memory asc, model_id asc
        chosen = min(
            pool,
            key=lambda e: (
                -(e.utility_score if e.utility_score is not None else -1e9),
                -round(e.p_correct_calibrated, 9),
                round(e.pred_latency_ms, 6),
                round(e.pred_memory_mb, 6),
                e.model_id,
            ),
        )
        suffix = " (fallback below confidence threshold)" if fell_back else ""
        return RoutingDecision(
            selected_model=chosen.model_id,
            abstained=False,
            abstention_reason=None,
            selection_reason=(
                f"Selected {chosen.model_id} under {self.config.mode} policy{suffix}: "
                f"P(correct)={chosen.p_correct_calibrated:.3f}, "
                f"pred_lat={chosen.pred_latency_ms:.1f}ms, pred_mem={chosen.pred_memory_mb:.1f}MB, "
                f"utility={chosen.utility_score:.4f}."
            ),
            policy_mode=self.config.mode,
            candidate_evaluations=evals,
        )
