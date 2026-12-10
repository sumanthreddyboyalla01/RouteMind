"""Phase 5 metrics aggregation, verification confusion, recovery, cache & ablation plots (Tasks T, U, Y)."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.analytics import wilson_confidence_interval
from benchmarks.reporting import compute_percentile


def aggregate_adaptive_policy_metrics(
    policy_name: str,
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Task T quality, verification confusion, fallback effectiveness, cache, and latency metrics."""
    total = len(records)
    completed = [r for r in records if r["status"] == "completed"]
    abstained = [r for r in records if r["status"] == "abstained"]

    # Exclude only inherently unevaluated open-ended / deferred-code tasks from ground-truth accuracy denominators
    evaluable_final = [r for r in records if r.get("final_eval_status") != "unevaluated"]
    evaluable_init = [r for r in records if r.get("initial_eval_status") != "unevaluated"]
    answered_eval = [r for r in completed if r.get("final_eval_status") in ("correct", "incorrect")]

    init_correct = sum(1 for r in evaluable_init if r.get("initial_eval_status") == "correct")
    final_correct = sum(1 for r in evaluable_final if r.get("final_eval_status") == "correct")
    pure_llm_correct = sum(
        1
        for r in evaluable_final
        if r.get("final_eval_status") == "correct" and r.get("final_source") != "deterministic_solver"
    )
    ans_correct = sum(1 for r in answered_eval if r.get("final_eval_status") == "correct")

    # Track incorrect recovered vs correct damaged strictly over paired evaluable items
    recovered_incorrect = sum(
        1
        for r in evaluable_final
        if r.get("initial_eval_status") == "incorrect" and r.get("final_eval_status") == "correct"
    )
    damaged_correct = sum(
        1
        for r in evaluable_final
        if r.get("initial_eval_status") == "correct" and r.get("final_eval_status") == "incorrect"
    )

    # Verification confusion & coverage strictly over evaluable initial responses
    ver_tp = ver_fp = ver_tn = ver_fn = 0
    uncertain_ver_count = 0
    unsupported_ver_count = 0
    incorrect_initial_total = sum(1 for r in evaluable_init if r.get("initial_eval_status") == "incorrect")
    for r in evaluable_init:
        iv = (r.get("initial_verification") or {}).get("status")
        if iv == "UNCERTAIN":
            uncertain_ver_count += 1
            continue
        if iv in ("UNSUPPORTED", "ERROR", None):
            unsupported_ver_count += 1
            continue
        truth_ok = r.get("initial_eval_status") == "correct"
        pred_ok = iv == "VERIFIED"
        if pred_ok and truth_ok:
            ver_tp += 1
        elif pred_ok and not truth_ok:
            ver_fp += 1
        elif not pred_ok and not truth_ok:
            ver_tn += 1
        else:
            ver_fn += 1

    supported_ver_count = ver_tp + ver_fp + ver_tn + ver_fn
    ver_coverage = (supported_ver_count / len(evaluable_init)) if evaluable_init else 0.0
    err_det_prec = (ver_tn / (ver_tn + ver_fn)) if (ver_tn + ver_fn) else None
    err_det_rec = (ver_tn / incorrect_initial_total) if incorrect_initial_total else None

    # Recovery statistics across ALL requests
    recovery_activated = sum(1 for r in records if (r.get("attempt_count") or 1) > 1 or r.get("final_source") == "deterministic_solver")
    same_retries = sum(1 for r in records if any(a.get("action_type") == "retry_same_model" for a in r.get("attempts") or []))
    cross_escalations = sum(1 for r in records if any(a.get("action_type") == "escalate_model" for a in r.get("attempts") or []))
    solver_used = sum(1 for r in records if r.get("final_source") == "deterministic_solver")
    budget_exhausted = sum(1 for r in records if r.get("budget_exhaustion_reason"))

    # Cache hit metrics
    exact_hits = sum(1 for r in records if r.get("final_source") == "exact_cache")
    sem_hits = sum(1 for r in records if r.get("final_source") == "semantic_cache")
    avoided_gens = exact_hits + sem_hits

    def _mean(vals: list[Optional[float]]) -> Optional[float]:
        clean = [float(v) for v in vals if v is not None]
        return float(statistics.mean(clean)) if clean else None

    def _median(vals: list[Optional[float]]) -> Optional[float]:
        clean = [float(v) for v in vals if v is not None]
        return float(statistics.median(clean)) if clean else None

    tot_lats = [float(r["total_user_latency_ms"]) for r in records if r.get("total_user_latency_ms") is not None]
    ver_lats = [r.get("verification_duration_ms") for r in records]
    cache_lats = [r.get("response_cache_lookup_ms") for r in records]
    sw_lats = [r.get("model_switch_ms") for r in completed]
    priv_rams = [r.get("sampled_peak_process_tree_private_mb") for r in records]
    attempts_counts = [float(r.get("attempt_count") or 1) for r in records]
    tokens_all = [float(r.get("total_generated_tokens_all_attempts") or 0) for r in records]

    final_acc = (final_correct / len(evaluable_final)) if evaluable_final else None
    init_acc = (init_correct / len(evaluable_init)) if evaluable_init else None
    ans_acc = (ans_correct / len(answered_eval)) if answered_eval else None
    ci_lo, ci_hi = wilson_confidence_interval(final_correct, len(evaluable_final))

    ver_prec = (ver_tp / (ver_tp + ver_fp)) if (ver_tp + ver_fp) else None
    ver_rec = (ver_tp / (ver_tp + ver_fn)) if (ver_tp + ver_fn) else None
    false_accept_rate = (ver_fp / (ver_fp + ver_tn)) if (ver_fp + ver_tn) else None
    false_reject_rate = (ver_fn / (ver_fn + ver_tp)) if (ver_fn + ver_tp) else None

    per_query_final = {
        r["item_id"]: (r.get("status") == "completed" and r.get("final_eval_status") == "correct")
        for r in evaluable_final
    }

    return {
        "policy": policy_name,
        "total_requests": total,
        "completed_requests": len(completed),
        "abstained_requests": len(abstained),
        "completion_rate": (len(completed) / total) if total else 0.0,
        "abstention_rate": (len(abstained) / total) if total else 0.0,
        "answer_coverage": (len(answered_eval) / len(evaluable_final)) if evaluable_final else 0.0,
        "evaluable_count": len(evaluable_final),
        "initial_accuracy": init_acc,
        "final_e2e_accuracy": final_acc,
        "pure_llm_e2e_accuracy": (pure_llm_correct / len(evaluable_final)) if evaluable_final else None,
        "final_e2e_ci95": [ci_lo, ci_hi],
        "answered_accuracy": ans_acc,
        "recovered_incorrect_count": recovered_incorrect,
        "damaged_correct_count": damaged_correct,
        "verification_confusion": {"tp": ver_tp, "fp": ver_fp, "tn": ver_tn, "fn": ver_fn},
        "verification_coverage": ver_coverage,
        "supported_verification_count": supported_ver_count,
        "uncertain_verification_count": uncertain_ver_count,
        "unsupported_verification_count": unsupported_ver_count,
        "error_detection_precision": err_det_prec,
        "error_detection_recall": err_det_rec,
        "verification_precision": ver_prec,
        "verification_recall": ver_rec,
        "false_acceptance_rate": false_accept_rate,
        "false_rejection_rate": false_reject_rate,
        "recovery_activation_rate": (recovery_activated / total) if total else 0.0,
        "same_model_retry_rate": (same_retries / total) if total else 0.0,
        "cross_model_escalation_rate": (cross_escalations / total) if total else 0.0,
        "deterministic_solver_rate": (solver_used / total) if total else 0.0,
        "budget_exhaustion_rate": (budget_exhausted / total) if total else 0.0,
        "mean_attempts_per_request": _mean(attempts_counts),
        "total_generated_tokens": int(sum(tokens_all)),
        "exact_cache_hit_rate": (exact_hits / total) if total else 0.0,
        "semantic_cache_hit_rate": (sem_hits / total) if total else 0.0,
        "avoided_generation_requests": avoided_gens,
        "mean_cache_lookup_ms": _mean(cache_lats),
        "mean_total_latency_ms": _mean(tot_lats),
        "median_total_latency_ms": _median(tot_lats),
        "p95_total_latency_ms": compute_percentile(tot_lats, 95.0),
        "mean_verification_ms": _mean(ver_lats),
        "mean_switch_ms": _mean(sw_lats),
        "mean_private_ram_mb": _mean(priv_rams),
        "total_switches": sum(int(r.get("total_model_switches") or 0) for r in records),
        "source_counts": dict(Counter(r.get("final_source") for r in records)),
        "per_query_final": per_query_final,
    }


def _save_plot(fig: plt.Figure, out_png: Path, data: dict[str, Any]) -> str:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    out_png.with_suffix(".data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return str(out_png)


def generate_adaptive_plots(
    output_dir: Path,
    summaries: Sequence[dict[str, Any]],
    all_records: Sequence[dict[str, Any]],
    cache_stage: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """Generate Task Y plots strictly from actual Phase 5 records."""
    pdir = Path(output_dir) / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    if not summaries:
        return paths

    names = [s["policy"] for s in summaries]
    init_acc = [(s.get("initial_accuracy") or 0.0) * 100.0 for s in summaries]
    fin_acc = [(s.get("final_e2e_accuracy") or 0.0) * 100.0 for s in summaries]
    lats = [s.get("mean_total_latency_ms") or 0.0 for s in summaries]
    rams = [s.get("mean_private_ram_mb") or 0.0 for s in summaries]
    switches = [s.get("total_switches", 0) for s in summaries]
    ver_ms = [s.get("mean_verification_ms") or 0.0 for s in summaries]

    # 1. Accuracy before vs after recovery + recovered/damaged counts
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    x = np.arange(len(names))
    w = 0.36
    axes[0].bar(x - w / 2, init_acc, width=w, label="Initial Accuracy (%)", color="lightsteelblue")
    axes[0].bar(x + w / 2, fin_acc, width=w, label="Final E2E Accuracy (%)", color="seagreen")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("Initial vs Final Accuracy Across Policies")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    rec_cnts = [s.get("recovered_incorrect_count", 0) for s in summaries]
    dmg_cnts = [s.get("damaged_correct_count", 0) for s in summaries]
    axes[1].bar(x - w / 2, rec_cnts, width=w, label="Incorrect Recovered", color="teal")
    axes[1].bar(x + w / 2, dmg_cnts, width=w, label="Correct Damaged", color="crimson")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("Query Count")
    axes[1].set_title("Recovery Gain vs Regression")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    paths["accuracy_before_after"] = _save_plot(
        fig,
        pdir / "adaptive_accuracy_before_after.png",
        {"names": names, "initial_acc": init_acc, "final_acc": fin_acc, "recovered": rec_cnts, "damaged": dmg_cnts},
    )

    # 2. Latency vs Accuracy + Memory vs Accuracy + Switching
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].scatter(lats, fin_acc, s=80, color="royalblue")
    for nm, lx, ay in zip(names, lats, fin_acc):
        axes[0].annotate(nm, (lx, ay), fontsize=7, xytext=(4, 3), textcoords="offset points")
    axes[0].set_xlabel("Mean E2E Latency (ms)")
    axes[0].set_ylabel("Final Accuracy (%)")
    axes[0].set_title("Accuracy vs End-to-End Latency")
    axes[0].grid(alpha=0.3)

    axes[1].scatter(rams, fin_acc, s=80, color="darkorange")
    for nm, rx, ay in zip(names, rams, fin_acc):
        axes[1].annotate(nm, (rx, ay), fontsize=7, xytext=(4, 3), textcoords="offset points")
    axes[1].set_xlabel("Mean Private RAM (MB)")
    axes[1].set_ylabel("Final Accuracy (%)")
    axes[1].set_title("Accuracy vs Private Memory")
    axes[1].grid(alpha=0.3)

    axes[2].barh(x, switches, color="slateblue")
    axes[2].set_yticks(x)
    axes[2].set_yticklabels(names, fontsize=8)
    axes[2].set_xlabel("Total Model Switches")
    axes[2].set_title("Model Switching Frequency")
    axes[2].grid(axis="x", alpha=0.3)
    paths["adaptive_tradeoffs"] = _save_plot(
        fig,
        pdir / "adaptive_tradeoffs.png",
        {"names": names, "latency_ms": lats, "ram_mb": rams, "final_acc": fin_acc, "switches": switches},
    )

    # 3. Verification confusion & overhead + Attempts distribution
    tot_tp = sum((s.get("verification_confusion") or {}).get("tp", 0) for s in summaries)
    tot_fp = sum((s.get("verification_confusion") or {}).get("fp", 0) for s in summaries)
    tot_tn = sum((s.get("verification_confusion") or {}).get("tn", 0) for s in summaries)
    tot_fn = sum((s.get("verification_confusion") or {}).get("fn", 0) for s in summaries)
    att_hist = Counter(int(r.get("attempt_count") or 1) for r in all_records)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    cm = np.array([[tot_tp, tot_fp], [tot_fn, tot_tn]])
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Pred VERIFIED", "Pred INVALID"])
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["Actually Correct", "Actually Incorrect"])
    for (r_i, c_i), val in np.ndenumerate(cm):
        axes[0].text(c_i, r_i, str(val), ha="center", va="center", color="black", fontweight="bold")
    axes[0].set_title("Verifier Confusion (Evaluable Initial)")

    axes[1].barh(x, ver_ms, color="mediumaquamarine")
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(names, fontsize=8)
    axes[1].set_xlabel("Mean Verification Overhead (ms)")
    axes[1].set_title("Verification Latency")
    axes[1].grid(axis="x", alpha=0.3)

    a_keys = sorted(att_hist.keys())
    axes[2].bar([str(k) for k in a_keys], [att_hist[k] for k in a_keys], color="coral")
    axes[2].set_xlabel("Attempts Used")
    axes[2].set_ylabel("Requests")
    axes[2].set_title("Recovery Attempts Distribution")
    axes[2].grid(axis="y", alpha=0.3)
    paths["verification_and_attempts"] = _save_plot(
        fig,
        pdir / "verification_and_attempts.png",
        {"confusion": {"tp": tot_tp, "fp": tot_fp, "tn": tot_tn, "fn": tot_fn}, "ver_ms": ver_ms, "attempts_hist": dict(att_hist)},
    )

    # 4. Cache performance & adversarial evaluation if supplied
    if cache_stage:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        ex = cache_stage.get("exact_miss_vs_hit") or {}
        axes[0].bar(
            ["Uncached Miss", "Exact Memory Hit"],
            [ex.get("miss_total_ms") or 0.0, ex.get("hit_total_ms") or 0.0],
            color=["tomato", "limegreen"],
        )
        axes[0].set_ylabel("Total Latency (ms)")
        axes[0].set_title("Live Exact Cache Miss vs Hit Latency")
        axes[0].grid(axis="y", alpha=0.3)

        ho = cache_stage.get("semantic_adversarial_heldout") or {}
        if ho:
            axes[1].bar(
                ["Eq Hit Rate", "Precision", "False Reuse"],
                [
                    (ho.get("equivalent_hit_rate") or 0.0) * 100.0,
                    (ho.get("semantic_cache_precision") or 0.0) * 100.0,
                    (ho.get("false_reuse_rate") or 0.0) * 100.0,
                ],
                color=["royalblue", "seagreen", "crimson"],
            )
            axes[1].set_ylim(0, 110)
            axes[1].set_ylabel("Percentage (%)")
            axes[1].set_title("Held-Out Semantic Cache Adversarial Suite")
            axes[1].grid(axis="y", alpha=0.3)
        paths["cache_performance"] = _save_plot(
            fig, pdir / "cache_performance_and_adversarial.png", cache_stage
        )

    return paths
