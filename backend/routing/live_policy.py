"""Live routing policies combining neural/heuristic predictions, feasibility filtering, and switching costs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from backend.features.extractor import CandidateModelMetadata
from backend.monitoring.hardware_state import LiveHardwareState
from backend.monitoring.resource_guard import ResourceGuard
from backend.orchestration.deadlines import RequestDeadline
from backend.orchestration.residency import ModelResidencyManager
from backend.registry.model_registry import LiveCandidateEntry
from backend.routing.baselines import (
    AlwaysModelPredictor,
    QueryLengthHeuristicPredictor,
    ResourceAwareHeuristicPredictor,
)
from backend.routing.policy import (
    CandidatePrediction,
    PolicyCandidateEvaluation,
    RoutingDecision,
    RoutingPolicy,
    RoutingPolicyConfig,
)
from backend.routing.switching_cost import (
    SwitchingCostBreakdown,
    SwitchingCostConfig,
    compute_switching_aware_utility,
)

LivePolicyName = Literal[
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
    "verified",
    "adaptive",
    "resident_first",
    "small_first_verified",
    "small_first_fallback",
    "neural_verified",
    "neural_residency_fallback",
    "verification_deterministic",
    "cache_enabled_adaptive",
    "switching_aware_v2",
    "small_first_same_retry",
]

NEURAL_LIVE_POLICIES: frozenset[str] = frozenset(
    {
        "quality_first",
        "latency_first",
        "memory_first",
        "balanced",
        "confidence_abstention",
        "switching_aware",
        "verified",
        "adaptive",
        "neural_verified",
        "neural_residency_fallback",
        "cache_enabled_adaptive",
        "switching_aware_v2",
    }
)


_FROZEN_BUNDLE_TRUST_ANCHORS: dict[str, dict[str, str]] = {
    "2026-12-09T17:07:26.053493+00:00": {
        "metadata_sha256": "a87d1ac9104879c39f66c63be41675843ed6cfbea7ff2d50e075a42b6ad67375",
        "lock_sha256": "c6847d2953bfd9af1af74d025bcc91602a43599a86637023b70dccb83ead0141",
        "weights_sha256": "07ce026d907c3fdf805727ca2dbf00a656581b1ac108698be9347a5be50b261d",
    }
}


def verify_router_bundle_integrity(
    model_dir: Path,
    require_frozen_lock: bool = True,
    verify_trust_anchor: bool = True,
) -> dict[str, Any]:
    """Verify SHA-256 checksums, path containment, and mandatory freeze lock of exported router bundle."""
    m_dir = Path(model_dir).resolve()
    meta_path = m_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing router metadata.json in {m_dir}")
    meta_bytes = meta_path.read_bytes()
    meta = json.loads(meta_bytes.decode("utf-8"))
    checksums: dict[str, str] = meta.get("artifact_checksums_sha256") or {}

    verified_files: dict[str, bool] = {}
    mismatched_files: list[str] = []
    core_required = {
        "router_weights.npz",
        "model_config.json",
        "feature_preprocessor.json",
        "calibration.json",
        "policy_config.json",
        "candidate_catalog.json",
    }
    for rel, expected in checksums.items():
        if rel == "frozen_eval_config.json":
            continue
        raw_target = m_dir / rel
        if raw_target.is_symlink():
            verified_files[rel] = False
            mismatched_files.append(f"{rel}:symlink_rejected")
            continue
        p = raw_target.resolve()
        try:
            contained = p.is_relative_to(m_dir)
        except Exception:
            contained = False
        if not contained or ".." in Path(rel).parts or Path(rel).is_absolute():
            verified_files[rel] = False
            mismatched_files.append(f"{rel}:path_escape")
            continue
        if not p.exists() or not p.is_file():
            verified_files[rel] = False
            mismatched_files.append(f"{rel}:missing")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        ok = actual == expected
        verified_files[rel] = ok
        if not ok:
            mismatched_files.append(f"{rel}:checksum_mismatch")

    for req in core_required:
        if req not in verified_files:
            mismatched_files.append(f"{req}:missing_from_manifest")

    lock_match: Optional[bool] = None
    lock_path = m_dir / "frozen_eval_config.json"
    if not lock_path.exists():
        if require_frozen_lock:
            lock_match = False
            mismatched_files.append("frozen_eval_config.json:missing")
    else:
        lock_bytes = lock_path.read_bytes()
        try:
            lock = json.loads(lock_bytes.decode("utf-8"))
        except Exception:
            lock = {}
            lock_match = False
            mismatched_files.append("frozen_eval_config.json:invalid_json")

        if lock_match is None:
            actual_meta_sha = hashlib.sha256(meta_bytes).hexdigest()
            actual_weights_sha = (
                hashlib.sha256((m_dir / "router_weights.npz").read_bytes()).hexdigest()
                if (m_dir / "router_weights.npz").exists()
                else ""
            )
            policy_cfg = {}
            if (m_dir / "policy_config.json").exists():
                try:
                    policy_cfg = json.loads((m_dir / "policy_config.json").read_text(encoding="utf-8"))
                except Exception:
                    policy_cfg = {}
            thresh_ok = (
                lock.get("confidence_threshold") is None
                or float(lock.get("confidence_threshold", -1)) == float(policy_cfg.get("min_confidence_threshold", -2))
            )
            lock_match = (
                actual_meta_sha == lock.get("metadata_sha256")
                and (lock.get("weights_sha256") is None or actual_weights_sha == lock.get("weights_sha256"))
                and verified_files.get("router_weights.npz", False)
                and thresh_ok
            )
            if not lock_match:
                mismatched_files.append("frozen_eval_config.json:lock_mismatch")

            exp_ver = str(meta.get("exported_at_utc") or "")
            is_repo_v1 = m_dir.name == "v1" and m_dir.parent.name == "router"
            if verify_trust_anchor and is_repo_v1 and exp_ver not in _FROZEN_BUNDLE_TRUST_ANCHORS:
                lock_match = False
                mismatched_files.append("frozen_eval_config.json:untrusted_v1_timestamp")
            elif verify_trust_anchor and exp_ver in _FROZEN_BUNDLE_TRUST_ANCHORS:
                anchor = _FROZEN_BUNDLE_TRUST_ANCHORS[exp_ver]
                actual_lock_sha = hashlib.sha256(lock_bytes).hexdigest()
                if actual_meta_sha != anchor["metadata_sha256"] or actual_lock_sha != anchor["lock_sha256"]:
                    lock_match = False
                    mismatched_files.append("frozen_eval_config.json:trust_anchor_mismatch")

    return {
        "valid": len(mismatched_files) == 0 and (lock_match is True if require_frozen_lock else lock_match is not False),
        "verified_files": verified_files,
        "mismatched_files": mismatched_files,
        "frozen_lock_valid": lock_match,
        "router_artifact_version": meta.get("exported_at_utc"),
        "embedding_provider": meta.get("embedding_provider"),
        "embedding_dim": meta.get("embedding_dim"),
    }


class LiveRoutingOutcome(BaseModel):
    """Structured live policy selection output with excluded candidates and cost breakdown."""

    policy_name: str
    routing_backend: str
    degraded_reason: Optional[str] = None
    selected_model: Optional[str] = None
    abstained: bool
    abstention_reason: Optional[str] = None
    selection_reason: str
    excluded_candidates: dict[str, str] = Field(default_factory=dict)
    candidate_evaluations: list[dict[str, Any]] = Field(default_factory=list)
    switching_breakdowns: list[SwitchingCostBreakdown] = Field(default_factory=list)
    selected_prediction: Optional[CandidatePrediction] = None
    feature_extraction_ms: Optional[float] = None
    routing_decision_ms: float


class LivePolicyEngine:
    """Applies hard candidate feasibility filtering and ranks feasible models for live policies."""

    def __init__(
        self,
        base_policy_config: Optional[RoutingPolicyConfig] = None,
        switching_config: Optional[SwitchingCostConfig] = None,
        enforce_deadline_feasibility: bool = True,
    ) -> None:
        self.base_policy_config = base_policy_config or RoutingPolicyConfig()
        self.switching_config = switching_config or SwitchingCostConfig()
        self.enforce_deadline_feasibility = bool(enforce_deadline_feasibility)

    def filter_and_score_heuristic(
        self,
        policy_name: str,
        query: str,
        hardware_state: LiveHardwareState,
        registry_entries: dict[str, LiveCandidateEntry],
        candidate_ids: Sequence[str],
        candidate_catalog: dict[str, CandidateModelMetadata],
        deadline: Optional[RequestDeadline] = None,
        residency_manager: Optional[ModelResidencyManager] = None,
        guard: Optional[ResourceGuard] = None,
        degraded_reason: Optional[str] = None,
        routing_backend: Optional[str] = None,
        feature_extraction_ms: float = 0.0,
    ) -> LiveRoutingOutcome:
        """Select a candidate using heuristic or fixed baselines with full hard feasibility filtering."""
        hw_ctx = hardware_state.to_hardware_context()
        if policy_name in (
            "always_0.5b",
            "small_first_verified",
            "small_first_fallback",
            "small_first_same_retry",
            "verification_deterministic",
        ):
            predictor: Any = AlwaysModelPredictor("qwen2.5:0.5b")
        elif policy_name == "always_1.5b":
            predictor = AlwaysModelPredictor("qwen2.5:1.5b")
        elif policy_name == "resident_first":
            res_cands = [m for m in hardware_state.resident_models if m in candidate_ids]
            pref = res_cands[0] if res_cands else (
                "qwen2.5:0.5b" if "qwen2.5:0.5b" in candidate_ids else candidate_ids[0]
            )
            predictor = AlwaysModelPredictor(pref)
        elif policy_name == "query_length_heuristic":
            predictor = QueryLengthHeuristicPredictor(char_threshold=160)
        else:
            predictor = ResourceAwareHeuristicPredictor()

        all_known = [cid for cid in candidate_ids if cid in candidate_catalog]
        if not all_known:
            return LiveRoutingOutcome(
                policy_name=policy_name,
                routing_backend=routing_backend or policy_name,
                degraded_reason=degraded_reason,
                selected_model=None,
                abstained=True,
                abstention_reason="no_supported_candidates",
                selection_reason="No candidates matched catalog metadata.",
                routing_decision_ms=0.0,
            )

        preds_map = predictor.predict_candidates(
            [query], np.zeros((1, 1), dtype=np.float32), [hw_ctx], candidate_catalog, all_known
        )
        return self.select_from_predictions(
            policy_name=policy_name,
            predictions=preds_map[0],
            hardware_state=hardware_state,
            registry_entries=registry_entries,
            candidate_catalog=candidate_catalog,
            deadline=deadline,
            residency_manager=residency_manager,
            guard=guard,
            routing_backend=routing_backend or predictor.name,
            degraded_reason=degraded_reason,
            require_verified_digest=False,
            feature_extraction_ms=feature_extraction_ms,
        )

    def select_from_predictions(
        self,
        policy_name: str,
        predictions: Sequence[CandidatePrediction],
        hardware_state: LiveHardwareState,
        registry_entries: dict[str, LiveCandidateEntry],
        candidate_catalog: dict[str, CandidateModelMetadata],
        deadline: Optional[RequestDeadline] = None,
        residency_manager: Optional[ModelResidencyManager] = None,
        guard: Optional[ResourceGuard] = None,
        routing_backend: str = "neural_multitask_mlp",
        degraded_reason: Optional[str] = None,
        require_verified_digest: bool = True,
        confidence_threshold_override: Optional[float] = None,
        allow_abstention_override: Optional[bool] = None,
        feature_extraction_ms: float = 0.0,
    ) -> LiveRoutingOutcome:
        """Apply strict feasibility filtering then rank candidates under chosen live policy."""
        t0 = time.perf_counter()
        active_guard = guard or ResourceGuard(self.base_policy_config.safety_policy)
        hw_ctx = hardware_state.to_hardware_context()

        # Map policy name -> effective thresholds/weights without mutating frozen base config
        switching_policies = (
            "switching_aware",
            "switching_aware_v2",
            "verified",
            "adaptive",
            "neural_residency_fallback",
            "cache_enabled_adaptive",
        )
        if policy_name in (
            "always_0.5b",
            "always_1.5b",
            "query_length_heuristic",
            "resource_aware_heuristic",
            "resident_first",
            "small_first_verified",
            "small_first_fallback",
            "small_first_same_retry",
            "verification_deterministic",
        ):
            mode = "quality_first"
            allow_abs = False
            conf_thresh = 0.0
        elif policy_name == "confidence_abstention":
            mode = "balanced"
            allow_abs = True
            conf_thresh = (
                confidence_threshold_override
                if confidence_threshold_override is not None
                else self.base_policy_config.min_confidence_threshold
            )
        elif policy_name in switching_policies:
            mode = "balanced"
            allow_abs = (
                allow_abstention_override if allow_abstention_override is not None else False
            )
            conf_thresh = (
                confidence_threshold_override
                if confidence_threshold_override is not None
                else self.base_policy_config.min_confidence_threshold
            )
        elif policy_name == "neural_verified":
            mode = "balanced"
            allow_abs = (
                allow_abstention_override if allow_abstention_override is not None else False
            )
            conf_thresh = (
                confidence_threshold_override
                if confidence_threshold_override is not None
                else self.base_policy_config.min_confidence_threshold
            )
        else:
            mode = policy_name  # quality_first, latency_first, memory_first, balanced
            allow_abs = (
                allow_abstention_override if allow_abstention_override is not None else False
            )
            conf_thresh = (
                confidence_threshold_override
                if confidence_threshold_override is not None
                else self.base_policy_config.min_confidence_threshold
            )

        eff_cfg = self.base_policy_config.model_copy(
            update={
                "mode": mode,
                "min_confidence_threshold": conf_thresh,
                "allow_fallback_below_confidence": not allow_abs,
            }
        )
        policy_helper = RoutingPolicy(eff_cfg)

        excluded: dict[str, str] = {}
        feasible_preds: list[CandidatePrediction] = []
        eval_rows: list[dict[str, Any]] = []
        breakdowns: list[SwitchingCostBreakdown] = []

        rem_deadline_ms = deadline.remaining_ms() if deadline is not None else None
        queue_delay_ms = float(hardware_state.current_queue_depth) * 800.0

        for pred in predictions:
            cid = pred.model_id
            entry = registry_entries.get(cid)
            meta = candidate_catalog.get(cid)

            # 1. Registry availability, policy exclusion, health, and digest gates
            if entry is not None:
                if entry.excluded_by_policy:
                    excluded[cid] = entry.excluded_reason or "Excluded by default host memory policy."
                    eval_rows.append({"model_id": cid, "feasible": False, "feasibility_reason": excluded[cid]})
                    continue
                if not entry.available:
                    excluded[cid] = f"Candidate '{cid}' not installed or Ollama unavailable."
                    eval_rows.append({"model_id": cid, "feasible": False, "feasibility_reason": excluded[cid]})
                    continue
                if entry.health == "degraded":
                    excluded[cid] = f"Candidate health degraded ({entry.recent_failure_info})."
                    eval_rows.append({"model_id": cid, "feasible": False, "feasibility_reason": excluded[cid]})
                    continue
                if require_verified_digest and entry.digest_status in ("mismatch", "unvalidated_new_model"):
                    excluded[cid] = (
                        f"Model digest/support status '{entry.digest_status}' cannot run unvalidated neural predictions."
                    )
                    eval_rows.append({"model_id": cid, "feasible": False, "feasibility_reason": excluded[cid]})
                    continue

            # 2. Deterministic ResourceGuard check (never overridden by neural memory estimates)
            is_loaded = cid in hardware_state.resident_models
            est_file_mb = (
                float(entry.file_size_mb)
                if entry and entry.file_size_mb is not None
                else (float(meta.file_size_mb) if meta else float(pred.pred_memory_mb))
            )
            g_res = active_guard.check_pre_inference(
                snapshot=hardware_state.raw_snapshot,
                expected_model_size_bytes=int(est_file_mb * 1024 * 1024),
                model_already_loaded=is_loaded,
            )
            if not g_res.allowed:
                excluded[cid] = g_res.reason or f"Blocked by ResourceGuard ({g_res.status})"
                eval_rows.append({"model_id": cid, "feasible": False, "feasibility_reason": excluded[cid]})
                continue

            if not is_loaded:
                # If single-resident mode can swap out another model, compute effective post-unload available RAM
                est_needed = max(est_file_mb, float(pred.pred_memory_mb)) + eff_cfg.safety_policy.safety_margin_mb
                if hardware_state.ram_available_mb < est_needed and not hardware_state.resident_models:
                    excluded[cid] = (
                        f"Available RAM ({hardware_state.ram_available_mb:.1f} MB) below predicted demand+margin ({est_needed:.1f} MB)."
                    )
                    eval_rows.append({"model_id": cid, "feasible": False, "feasibility_reason": excluded[cid]})
                    continue

            # 3. Switching cost & deadline feasibility gate
            if residency_manager is not None:
                switch_ms, hyst_ms = residency_manager.estimate_switch_cost_ms(
                    cid, hardware_state.resident_models
                )
            else:
                switch_ms = 0.0 if is_loaded else 1500.0
                hyst_ms = 0.0

            bk = compute_switching_aware_utility(
                model_id=cid,
                p_correct_calibrated=pred.p_correct_calibrated,
                expected_generation_latency_ms=pred.pred_latency_ms,
                predicted_memory_mb=pred.pred_memory_mb,
                is_resident=is_loaded,
                model_transition_ms=switch_ms,
                hysteresis_penalty_ms=hyst_ms,
                queue_delay_ms=queue_delay_ms,
                feature_extraction_ms=feature_extraction_ms,
                config=self.switching_config,
            )
            if (
                self.enforce_deadline_feasibility
                and rem_deadline_ms is not None
                and bk.estimated_total_latency_ms > rem_deadline_ms
            ):
                excluded[cid] = (
                    f"Estimated total latency ({bk.estimated_total_latency_ms:.0f} ms) exceeds remaining "
                    f"deadline ({rem_deadline_ms:.0f} ms)."
                )
                eval_rows.append({"model_id": cid, "feasible": False, "feasibility_reason": excluded[cid]})
                continue

            breakdowns.append(bk)
            feasible_preds.append(pred)

        if not feasible_preds:
            return LiveRoutingOutcome(
                policy_name=policy_name,
                routing_backend=routing_backend,
                degraded_reason=degraded_reason,
                selected_model=None,
                abstained=True,
                abstention_reason="no_feasible_model",
                selection_reason="All candidate models excluded by feasibility checks.",
                excluded_candidates=excluded,
                candidate_evaluations=eval_rows,
                switching_breakdowns=[],
                selected_prediction=None,
                routing_decision_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if policy_name in (
            "switching_aware",
            "switching_aware_v2",
            "verified",
            "adaptive",
            "neural_residency_fallback",
            "cache_enabled_adaptive",
        ):
            confident = [
                (p, b)
                for p, b in zip(feasible_preds, breakdowns)
                if p.p_correct_calibrated >= conf_thresh
            ]
            if not confident and allow_abs:
                best_p = max(feasible_preds, key=lambda p: p.p_correct_calibrated)
                for b in breakdowns:
                    eval_rows.append(
                        {
                            "model_id": b.model_id,
                            "feasible": True,
                            "utility_score": b.utility_score,
                            "estimated_total_latency_ms": b.estimated_total_latency_ms,
                            "model_transition_ms": b.model_transition_ms,
                        }
                    )
                return LiveRoutingOutcome(
                    policy_name=policy_name,
                    routing_backend=routing_backend,
                    degraded_reason=degraded_reason,
                    selected_model=None,
                    abstained=True,
                    abstention_reason="low_confidence",
                    selection_reason=(
                        f"Abstained under switching_aware: max calibrated prob "
                        f"{best_p.p_correct_calibrated:.3f} < threshold {conf_thresh:.2f}."
                    ),
                    excluded_candidates=excluded,
                    candidate_evaluations=eval_rows,
                    switching_breakdowns=breakdowns,
                    selected_prediction=None,
                    routing_decision_ms=(time.perf_counter() - t0) * 1000.0,
                )

            pool = confident if confident else list(zip(feasible_preds, breakdowns))
            chosen_pred, chosen_bk = min(
                pool,
                key=lambda pb: (
                    -round(pb[1].utility_score, 9),
                    -round(pb[0].p_correct_calibrated, 9),
                    round(pb[1].estimated_total_latency_ms, 4),
                    round(pb[0].pred_memory_mb, 4),
                    pb[0].model_id,
                ),
            )
            extra_reason = ""
            # Phase 7 margin-gated & residency-preserving v2 selector preventing cold collapse into 1.5B
            if policy_name == "switching_aware_v2":
                small_pair = next((pb for pb in pool if pb[0].model_id == "qwen2.5:0.5b"), None)
                large_pair = next((pb for pb in pool if pb[0].model_id == "qwen2.5:1.5b"), None)
                if small_pair is not None and large_pair is not None:
                    sp, sb = small_pair
                    lp, _lb = large_pair
                    delta_p = lp.p_correct_calibrated - sp.p_correct_calibrated
                    small_res = "qwen2.5:0.5b" in hardware_state.resident_models
                    required_margin = 0.14 if small_res else 0.08
                    if (
                        hardware_state.ram_available_mb < 6000.0
                        or sp.p_correct_calibrated >= 0.55
                        or delta_p < required_margin
                    ):
                        chosen_pred, chosen_bk = sp, sb
                        extra_reason = (
                            f" [margin_gate_0.5b: delta_p={delta_p:.3f} < {required_margin:.2f} "
                            f"or p_05b={sp.p_correct_calibrated:.3f}>=0.55 / ram_headroom]"
                        )
            for p, b in zip(feasible_preds, breakdowns):
                eval_rows.append(
                    {
                        "model_id": p.model_id,
                        "feasible": True,
                        "p_correct_calibrated": p.p_correct_calibrated,
                        "pred_latency_ms": p.pred_latency_ms,
                        "pred_memory_mb": p.pred_memory_mb,
                        "model_transition_ms": b.model_transition_ms,
                        "estimated_total_latency_ms": b.estimated_total_latency_ms,
                        "utility_score": b.utility_score,
                    }
                )
            return LiveRoutingOutcome(
                policy_name=policy_name,
                routing_backend=routing_backend,
                degraded_reason=degraded_reason,
                selected_model=chosen_pred.model_id,
                abstained=False,
                selection_reason=(
                    f"Selected {chosen_pred.model_id} under switching_aware policy: "
                    f"P(correct)={chosen_pred.p_correct_calibrated:.3f}, "
                    f"est_total_lat={chosen_bk.estimated_total_latency_ms:.1f}ms "
                    f"(switch={chosen_bk.model_transition_ms:.0f}ms), "
                    f"pred_mem={chosen_pred.pred_memory_mb:.1f}MB, utility={chosen_bk.utility_score:.4f}.{extra_reason}"
                ),
                excluded_candidates=excluded,
                candidate_evaluations=eval_rows,
                switching_breakdowns=breakdowns,
                selected_prediction=chosen_pred,
                feature_extraction_ms=feature_extraction_ms,
                routing_decision_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Standard / non-switching policy delegates cleanly to RoutingPolicy over filtered candidates
        dec: RoutingDecision = policy_helper.select(feasible_preds, hw_ctx, candidate_catalog)
        for ev in dec.candidate_evaluations:
            eval_rows.append(ev.model_dump())
        chosen_pred_obj = next(
            (p for p in feasible_preds if p.model_id == dec.selected_model), None
        )
        return LiveRoutingOutcome(
            policy_name=policy_name,
            routing_backend=routing_backend,
            degraded_reason=degraded_reason,
            selected_model=dec.selected_model,
            abstained=dec.abstained,
            abstention_reason=dec.abstention_reason,
            selection_reason=dec.selection_reason,
            excluded_candidates=excluded,
            candidate_evaluations=eval_rows,
            switching_breakdowns=breakdowns,
            selected_prediction=chosen_pred_obj,
            feature_extraction_ms=feature_extraction_ms,
            routing_decision_ms=(time.perf_counter() - t0) * 1000.0,
        )
