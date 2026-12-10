"""Head-level predictive metrics and policy-level routing evaluation for Phase 3."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from backend.features.extractor import CandidateModelMetadata, HardwareContext
from backend.routing.calibration import (
    TemperatureScaler,
    evaluate_calibration,
    sigmoid_array,
)
from backend.routing.policy import CandidatePrediction, RoutingPolicy, RoutingPolicyConfig
from benchmarks.analytics import wilson_confidence_interval
from benchmarks.reporting import compute_percentile
from training.dataset import PairedObservationDataset


def evaluate_head_predictions(
    ds: PairedObservationDataset,
    q_logits: np.ndarray,
    pred_log_lat: np.ndarray,
    pred_mem_mb: np.ndarray,
    scaler: Optional[TemperatureScaler] = None,
) -> dict[str, Any]:
    """Compute Task M metrics for quality, latency, and memory prediction heads."""
    p_raw = sigmoid_array(q_logits)
    p_cal = scaler.predict_proba(q_logits) if scaler is not None else p_raw

    # Quality head metrics (end-to-end correctness target)
    qm = np.asarray(ds.end_to_end_mask, dtype=bool)
    y_q = np.asarray(ds.y_end_to_end_success[qm], dtype=int)
    pr_q = np.asarray(p_raw[qm], dtype=np.float64)
    pc_q = np.asarray(p_cal[qm], dtype=np.float64)
    y_hat = (pc_q >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y_q, pc_q)) if len(np.unique(y_q)) >= 2 else None
    pr_auc = float(average_precision_score(y_q, pc_q)) if len(np.unique(y_q)) >= 2 else None
    cm = confusion_matrix(y_q, y_hat, labels=[0, 1]).tolist() if y_q.size else [[0, 0], [0, 0]]

    roc_curve_pts: dict[str, list[float]] = {}
    pr_curve_pts: dict[str, list[float]] = {}
    if len(np.unique(y_q)) >= 2:
        fpr, tpr, _ = roc_curve(y_q, pc_q)
        prec, rec, _ = precision_recall_curve(y_q, pc_q)
        roc_curve_pts = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        pr_curve_pts = {"precision": prec.tolist(), "recall": rec.tolist()}

    cal_raw = evaluate_calibration(y_q, pr_q)
    cal_post = evaluate_calibration(y_q, pc_q)

    quality_metrics = {
        "n_valid": int(y_q.size),
        "positive_rate": float(np.mean(y_q)) if y_q.size else None,
        "accuracy": float(accuracy_score(y_q, y_hat)) if y_q.size else None,
        "precision": float(precision_score(y_q, y_hat, zero_division=0)) if y_q.size else None,
        "recall": float(recall_score(y_q, y_hat, zero_division=0)) if y_q.size else None,
        "f1": float(f1_score(y_q, y_hat, zero_division=0)) if y_q.size else None,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix_tn_fp_fn_tp": cm,
        "calibration_raw": cal_raw.model_dump(),
        "calibration_calibrated": cal_post.model_dump(),
        "roc_curve": roc_curve_pts,
        "pr_curve": pr_curve_pts,
    }

    # Latency head metrics (evaluated in milliseconds & log space on non-censored completed calls)
    lm = np.asarray(ds.latency_mask, dtype=bool)
    y_lat = np.asarray(ds.y_latency_ms[lm], dtype=np.float64)
    p_log_l = np.clip(np.asarray(pred_log_lat[lm], dtype=np.float64), 0.0, 14.0)
    p_lat = np.expm1(p_log_l)
    lat_metrics: dict[str, Any] = {"n_valid": int(y_lat.size), "censored_or_missing": int(np.sum(~lm))}
    if y_lat.size > 0:
        err = p_lat - y_lat
        abs_err = np.abs(err)
        rel_err = abs_err / np.maximum(y_lat, 1.0)
        log_mae = float(np.mean(np.abs(p_log_l - np.asarray(ds.y_log_latency[lm], dtype=np.float64))))
        lat_metrics.update(
            {
                "mae_ms": float(np.mean(abs_err)),
                "rmse_ms": float(np.sqrt(np.mean(err**2))),
                "median_abs_error_ms": float(np.median(abs_err)),
                "mean_relative_error": float(np.mean(rel_err)),
                "median_relative_error": float(np.median(rel_err)),
                "log_mae": log_mae,
                "y_true_ms": y_lat.tolist(),
                "y_pred_ms": p_lat.tolist(),
            }
        )

    # Memory head metrics (process-tree private memory MB)
    mm = np.asarray(ds.memory_mask, dtype=bool)
    y_mem = np.asarray(ds.y_memory_mb[mm], dtype=np.float64)
    p_mem = np.maximum(0.0, np.asarray(pred_mem_mb[mm], dtype=np.float64))
    mem_metrics: dict[str, Any] = {"n_valid": int(y_mem.size), "missing": int(np.sum(~mm))}
    if y_mem.size > 0:
        err_m = p_mem - y_mem
        abs_err_m = np.abs(err_m)
        rel_err_m = abs_err_m / np.maximum(y_mem, 1.0)
        high_thresh = float(np.percentile(y_mem, 75.0))
        high_mask = y_mem >= high_thresh
        mem_metrics.update(
            {
                "mae_mb": float(np.mean(abs_err_m)),
                "rmse_mb": float(np.sqrt(np.mean(err_m**2))),
                "mean_relative_error": float(np.mean(rel_err_m)),
                "underestimation_frequency": float(np.mean(p_mem < y_mem)),
                "high_memory_p75_threshold_mb": high_thresh,
                "high_memory_mae_mb": float(np.mean(abs_err_m[high_mask])) if np.any(high_mask) else None,
                "y_true_mb": y_mem.tolist(),
                "y_pred_mb": p_mem.tolist(),
            }
        )

    return {
        "quality_head": quality_metrics,
        "latency_head": lat_metrics,
        "memory_head": mem_metrics,
    }


def group_dataset_by_query(
    ds: PairedObservationDataset,
    q_logits: Optional[np.ndarray] = None,
    pred_log_lat: Optional[np.ndarray] = None,
    pred_mem_mb: Optional[np.ndarray] = None,
    scaler: Optional[TemperatureScaler] = None,
) -> list[dict[str, Any]]:
    """Group paired rows by unique sample_id for per-query routing evaluation."""
    by_sid: dict[str, dict[str, Any]] = {}
    p_raw = sigmoid_array(q_logits) if q_logits is not None else None
    p_cal = (
        scaler.predict_proba(q_logits)
        if (q_logits is not None and scaler is not None)
        else p_raw
    )

    for idx, sid in enumerate(ds.sample_ids):
        entry = by_sid.setdefault(
            sid,
            {
                "sample_id": sid,
                "prompt": ds.prompts[idx],
                "hardware_ctx": ds.hardware_contexts[idx],
                "ground_truth": {},
                "row_indices": [],
                "predictions": [],
            },
        )
        mid = ds.model_ids[idx]
        entry["row_indices"].append(idx)
        entry["ground_truth"][mid] = {
            "completed": bool(ds.y_completed[idx] >= 0.5),
            "end_to_end_correct": (
                bool(ds.y_end_to_end_success[idx] >= 0.5) if ds.end_to_end_mask[idx] else None
            ),
            "latency_ms": float(ds.y_latency_ms[idx]) if ds.latency_mask[idx] else None,
            "memory_mb": float(ds.y_memory_mb[idx]) if ds.memory_mask[idx] else None,
        }
        if p_raw is not None and p_cal is not None and pred_log_lat is not None and pred_mem_mb is not None:
            log_l = float(np.clip(pred_log_lat[idx], 0.0, 14.0))
            entry["predictions"].append(
                CandidatePrediction(
                    model_id=mid,
                    p_correct_raw=float(p_raw[idx]),
                    p_correct_calibrated=float(p_cal[idx]),
                    quality_logit=float(q_logits[idx]) if q_logits is not None else None,
                    pred_log_latency=log_l,
                    pred_latency_ms=max(0.0, float(np.expm1(log_l))),
                    pred_memory_mb=max(0.0, float(pred_mem_mb[idx])),
                )
            )
    return [by_sid[sid] for sid in sorted(by_sid.keys())]


def evaluate_routing_strategy(
    strategy_name: str,
    grouped_queries: Sequence[dict[str, Any]],
    predictions_by_idx: dict[int, list[CandidatePrediction]],
    policy_config: RoutingPolicyConfig,
    candidate_catalog: dict[str, CandidateModelMetadata],
    overhead_ms: Optional[float] = None,
) -> dict[str, Any]:
    """Simulate a routing policy over held-out queries using identical ResourceGuard constraints."""
    policy = RoutingPolicy(policy_config)
    total_queries = len(grouped_queries)
    answered_count = 0
    abstained_count = 0
    abstention_reasons: Counter[str] = Counter()
    selections: Counter[str] = Counter()

    all_correct_e2e = 0
    all_evaluable = 0
    answered_correct = 0
    answered_evaluable = 0
    feasible_selections = 0

    selected_lats: list[float] = []
    selected_mems: list[float] = []
    oracle_regret_acc_hits = 0
    oracle_correct_total = 0

    per_query_outcomes: dict[str, Optional[bool]] = {}

    for q_idx, q in enumerate(grouped_queries):
        preds = predictions_by_idx[q_idx]
        hw_ctx: HardwareContext = q["hardware_ctx"]
        decision = policy.select(preds, hw_ctx, candidate_catalog)
        gt_map: dict[str, dict[str, Any]] = q["ground_truth"]

        any_oracle_correct = any(v.get("end_to_end_correct") is True for v in gt_map.values())
        if any_oracle_correct:
            oracle_correct_total += 1

        if decision.abstained or decision.selected_model is None:
            abstained_count += 1
            abstention_reasons[decision.abstention_reason or "abstained"] += 1
            all_evaluable += 1
            per_query_outcomes[q["sample_id"]] = False
            continue

        chosen = decision.selected_model
        selections[chosen] += 1
        answered_count += 1
        eval_entry = next((e for e in decision.candidate_evaluations if e.model_id == chosen), None)
        if eval_entry and eval_entry.feasible:
            feasible_selections += 1

        obs = gt_map[chosen]
        corr = obs.get("end_to_end_correct")
        if corr is not None:
            all_evaluable += 1
            answered_evaluable += 1
            if corr:
                all_correct_e2e += 1
                answered_correct += 1
                if any_oracle_correct:
                    oracle_regret_acc_hits += 1
            per_query_outcomes[q["sample_id"]] = bool(corr)
        else:
            per_query_outcomes[q["sample_id"]] = None

        if obs.get("latency_ms") is not None:
            selected_lats.append(float(obs["latency_ms"]))
        if obs.get("memory_mb") is not None:
            selected_mems.append(float(obs["memory_mb"]))

    e2e_acc = (all_correct_e2e / all_evaluable) if all_evaluable else None
    ans_acc = (answered_correct / answered_evaluable) if answered_evaluable else None
    e2e_lo, e2e_hi = wilson_confidence_interval(all_correct_e2e, all_evaluable)
    ans_lo, ans_hi = wilson_confidence_interval(answered_correct, answered_evaluable)

    oracle_cov = (oracle_correct_total / total_queries) if total_queries else 0.0
    oracle_regret = (oracle_cov - (e2e_acc or 0.0)) if e2e_acc is not None else None

    return {
        "strategy": strategy_name,
        "total_queries": total_queries,
        "answered_queries": answered_count,
        "abstained_queries": abstained_count,
        "coverage": (answered_count / total_queries) if total_queries else None,
        "abstention_rate": (abstained_count / total_queries) if total_queries else None,
        "abstention_reasons": dict(abstention_reasons),
        "end_to_end_accuracy": e2e_acc,
        "end_to_end_accuracy_ci95": [e2e_lo, e2e_hi],
        "answered_accuracy": ans_acc,
        "answered_accuracy_ci95": [ans_lo, ans_hi],
        "oracle_accuracy_regret": oracle_regret,
        "mean_selected_latency_ms": float(np.mean(selected_lats)) if selected_lats else None,
        "median_selected_latency_ms": float(np.median(selected_lats)) if selected_lats else None,
        "p95_selected_latency_ms": compute_percentile(selected_lats, 95.0),
        "latency_sample_count": len(selected_lats),
        "mean_selected_memory_mb": float(np.mean(selected_mems)) if selected_mems else None,
        "max_selected_memory_mb": float(np.max(selected_mems)) if selected_mems else None,
        "hardware_feasibility_rate": (
            feasible_selections / answered_count if answered_count > 0 else 1.0
        ),
        "model_selections": dict(selections),
        "mean_router_overhead_ms": overhead_ms,
        "per_query_outcomes": per_query_outcomes,
    }


def paired_mcnemar_comparison(
    outcomes_a: dict[str, Optional[bool]],
    outcomes_b: dict[str, Optional[bool]],
) -> dict[str, Any]:
    """Exact/asymptotic paired McNemar comparison between strategy A and baseline B (e.g., Always 1.5B)."""
    common = sorted(set(outcomes_a.keys()) & set(outcomes_b.keys()))
    both_true = 0
    only_a = 0
    only_b = 0
    both_false = 0
    for sid in common:
        a = outcomes_a[sid]
        b = outcomes_b[sid]
        if a is None or b is None:
            continue
        if a and b:
            both_true += 1
        elif a and not b:
            only_a += 1
        elif b and not a:
            only_b += 1
        else:
            both_false += 1
    discordant = only_a + only_b
    p_value: Optional[float] = None
    if discordant > 0:
        # Exact binomial two-sided test under H0: p=0.5
        k = min(only_a, only_b)
        p_tail = sum(math.comb(discordant, i) * (0.5**discordant) for i in range(k + 1))
        p_value = min(1.0, 2.0 * p_tail)
    n_pairs = both_true + only_a + only_b + both_false
    return {
        "n_paired": n_pairs,
        "both_correct": both_true,
        "only_strategy_correct": only_a,
        "only_baseline_correct": only_b,
        "both_incorrect": both_false,
        "accuracy_diff": ((only_a - only_b) / n_pairs) if n_pairs else None,
        "exact_mcnemar_p_value": p_value,
    }
