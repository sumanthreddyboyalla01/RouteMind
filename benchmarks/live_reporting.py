"""Live orchestration metrics aggregation, paired tests, and real-data visualization."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.analytics import wilson_confidence_interval
from benchmarks.reporting import compute_percentile
from training.evaluate import paired_mcnemar_comparison


def aggregate_live_policy_metrics(
    policy_name: str,
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Task O quality, end-to-end latency, component breakdown, RAM, and reliability."""
    total = len(records)
    completed = [r for r in records if r["status"] == "completed"]
    abstained = [r for r in records if r["status"] == "abstained"]
    timeouts = [r for r in records if r["status"] in ("timeout", "partial_timeout")]
    cancelled = [r for r in records if r["status"] in ("cancelled", "partial_cancelled")]
    res_blocked = [r for r in records if r["status"] == "resource_blocked"]
    q_rejected = [r for r in records if r["status"] == "queue_rejected"]
    failed = [r for r in records if r["status"] == "failed"]

    evaluable = [r for r in records if r.get("evaluation_status") != "unevaluated"]
    correct_e2e = [r for r in completed if r.get("evaluation_status") == "correct"]
    answered_eval = [
        r for r in completed if r.get("evaluation_status") in ("correct", "incorrect")
    ]
    answered_correct = [r for r in answered_eval if r.get("evaluation_status") == "correct"]

    def _mean(vals: list[Optional[float]]) -> Optional[float]:
        present = [float(v) for v in vals if v is not None]
        return float(statistics.mean(present)) if present else None

    def _median(vals: list[Optional[float]]) -> Optional[float]:
        present = [float(v) for v in vals if v is not None]
        return float(statistics.median(present)) if present else None

    tot_lats = [float(r["total_user_latency_ms"]) for r in records if r.get("total_user_latency_ms") is not None]
    comp_tot_lats = [float(r["total_user_latency_ms"]) for r in completed if r.get("total_user_latency_ms") is not None]
    inf_lats = [r.get("inference_runtime_ms") for r in completed]
    ttfts = [r.get("time_to_first_token_ms") for r in completed]
    tps_vals = [r.get("tokens_per_second") for r in completed]
    q_waits = [r.get("queue_wait_ms") for r in records]
    feat_ms = [r.get("feature_extraction_ms") for r in records]
    dec_ms = [r.get("routing_decision_ms") for r in records]
    route_oh = [r.get("routing_overhead_ms") for r in records]
    load_ms = [r.get("model_load_ms") for r in completed]
    switch_ms = [r.get("model_switch_ms") for r in completed]

    sys_rams = [r.get("sampled_peak_system_ram_mb") for r in records if r.get("sampled_peak_system_ram_mb") is not None]
    priv_rams = [r.get("sampled_peak_process_tree_private_mb") for r in records if r.get("sampled_peak_process_tree_private_mb") is not None]
    emb_rams = [r.get("embedding_memory_delta_mb") for r in records]

    switches = sum(1 for r in records if r.get("model_switched"))
    cold_starts = sum(1 for r in completed if r.get("is_cold_start"))
    selections = Counter(r["selected_model"] for r in completed if r.get("selected_model"))
    cache_counts = Counter(r.get("embedding_cache_status") or "unknown" for r in records)

    e2e_acc = (len(correct_e2e) / len(evaluable)) if evaluable else None
    e2e_lo, e2e_hi = wilson_confidence_interval(len(correct_e2e), len(evaluable))
    ans_acc = (len(answered_correct) / len(answered_eval)) if answered_eval else None
    ans_lo, ans_hi = wilson_confidence_interval(len(answered_correct), len(answered_eval))

    per_query_outcomes = {
        r["item_id"]: (r.get("status") == "completed" and r.get("evaluation_status") == "correct")
        for r in evaluable
    }

    return {
        "policy": policy_name,
        "total_requests": total,
        "completed_requests": len(completed),
        "abstained_requests": len(abstained),
        "timeout_requests": len(timeouts),
        "cancelled_requests": len(cancelled),
        "resource_blocked_requests": len(res_blocked),
        "queue_rejected_requests": len(q_rejected),
        "failed_requests": len(failed),
        "completion_rate": (len(completed) / total) if total else 0.0,
        "abstention_rate": (len(abstained) / total) if total else 0.0,
        "answer_coverage": (len(answered_eval) / len(evaluable)) if evaluable else 0.0,
        "timeout_rate": (len(timeouts) / total) if total else 0.0,
        "resource_interruption_rate": (len(res_blocked) / total) if total else 0.0,
        "queue_rejection_rate": (len(q_rejected) / total) if total else 0.0,
        "invalid_or_failed_rate": (len(failed) / total) if total else 0.0,
        "evaluable_count": len(evaluable),
        "end_to_end_accuracy": e2e_acc,
        "end_to_end_accuracy_ci95": [e2e_lo, e2e_hi],
        "answered_accuracy": ans_acc,
        "answered_accuracy_ci95": [ans_lo, ans_hi],
        "mean_total_latency_ms": _mean(comp_tot_lats or tot_lats),
        "median_total_latency_ms": _median(comp_tot_lats or tot_lats),
        "p95_total_latency_ms": compute_percentile(comp_tot_lats or tot_lats, 95.0),
        "latency_sample_count": len(comp_tot_lats or tot_lats),
        "mean_inference_latency_ms": _mean(inf_lats),
        "mean_ttft_ms": _mean(ttfts),
        "mean_tokens_per_second": _mean(tps_vals),
        "mean_queue_wait_ms": _mean(q_waits),
        "mean_feature_extraction_ms": _mean(feat_ms),
        "mean_routing_decision_ms": _mean(dec_ms),
        "mean_routing_overhead_ms": _mean(route_oh),
        "mean_model_load_ms": _mean(load_ms),
        "mean_model_switch_ms": _mean(switch_ms),
        "mean_peak_system_ram_mb": _mean(sys_rams),
        "max_peak_system_ram_mb": max(sys_rams) if sys_rams else None,
        "mean_private_ram_mb": _mean(priv_rams),
        "max_private_ram_mb": max(priv_rams) if priv_rams else None,
        "mean_embedding_memory_delta_mb": _mean(emb_rams),
        "model_switch_count": switches,
        "cold_start_count": cold_starts,
        "model_selections": dict(selections),
        "embedding_cache_counts": dict(cache_counts),
        "per_query_outcomes": per_query_outcomes,
    }


def _save_plot(fig: plt.Figure, out_png: Path, payload: dict[str, Any]) -> str:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    out_png.with_suffix(".data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(out_png)


def generate_live_plots(
    output_dir: Path,
    policy_summaries: Sequence[dict[str, Any]],
    all_records: Sequence[dict[str, Any]],
    workload_summaries: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """Render Task S live performance & safety charts strictly from recorded live runs."""
    plots_dir = Path(output_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    if policy_summaries:
        names = [s["policy"] for s in policy_summaries]
        tot_lats = [s.get("mean_total_latency_ms") or 0.0 for s in policy_summaries]
        route_ms = [s.get("mean_routing_overhead_ms") or 0.0 for s in policy_summaries]
        q_ms = [s.get("mean_queue_wait_ms") or 0.0 for s in policy_summaries]
        sw_ms = [s.get("mean_model_switch_ms") or 0.0 for s in policy_summaries]
        inf_ms = [s.get("mean_inference_latency_ms") or 0.0 for s in policy_summaries]
        accs = [(s.get("end_to_end_accuracy") or 0.0) * 100.0 for s in policy_summaries]
        mems = [s.get("mean_private_ram_mb") or 0.0 for s in policy_summaries]
        covs = [(s.get("answer_coverage") or 0.0) * 100.0 for s in policy_summaries]
        switches = [s.get("model_switch_count", 0) for s in policy_summaries]

        # 1. End-to-end latency & component breakdown
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        y = np.arange(len(names))
        axes[0].barh(y, tot_lats, color="steelblue")
        axes[0].set_yticks(y, labels=names)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Mean Total User Latency (ms)")
        axes[0].set_title("Live End-to-End Latency by Policy")
        axes[0].grid(axis="x", alpha=0.3)

        x = np.arange(len(names))
        axes[1].bar(x, route_ms, label="Routing Overhead")
        axes[1].bar(x, q_ms, bottom=route_ms, label="Queue Wait")
        axes[1].bar(x, sw_ms, bottom=np.array(route_ms) + np.array(q_ms), label="Model Switch/Load")
        axes[1].bar(x, inf_ms, bottom=np.array(route_ms) + np.array(q_ms) + np.array(sw_ms), label="Ollama Inference")
        axes[1].set_xticks(x, labels=names, rotation=30, ha="right")
        axes[1].set_ylabel("Mean Duration (ms)")
        axes[1].set_title("Latency Component Breakdown")
        axes[1].legend()
        paths["live_latency_by_policy"] = _save_plot(
            fig,
            plots_dir / "live_latency_by_policy.png",
            {"names": names, "total_latency_ms": tot_lats, "routing_ms": route_ms, "queue_ms": q_ms, "switch_ms": sw_ms, "inference_ms": inf_ms},
        )

        # 2. Accuracy vs Latency / Memory / Coverage
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        for nm, a, l, m, c in zip(names, accs, tot_lats, mems, covs):
            axes[0].scatter(l, a, s=60)
            axes[0].annotate(nm, (l, a), fontsize=7, xytext=(4, 2), textcoords="offset points")
            axes[1].scatter(m, a, s=60, color="tab:orange")
            axes[1].annotate(nm, (m, a), fontsize=7, xytext=(4, 2), textcoords="offset points")
            axes[2].scatter(c, a, s=60, color="tab:green")
            axes[2].annotate(nm, (c, a), fontsize=7, xytext=(4, 2), textcoords="offset points")
        axes[0].set_title("Live Accuracy vs Total Latency")
        axes[0].set_xlabel("Mean Total Latency (ms)")
        axes[0].set_ylabel("E2E Accuracy (%)")
        axes[0].grid(alpha=0.3)
        axes[1].set_title("Live Accuracy vs Private RAM")
        axes[1].set_xlabel("Mean Process-Tree Private RAM (MB)")
        axes[1].grid(alpha=0.3)
        axes[2].set_title("Coverage vs E2E Accuracy")
        axes[2].set_xlabel("Answer Coverage (%)")
        axes[2].grid(alpha=0.3)
        paths["live_tradeoffs"] = _save_plot(
            fig,
            plots_dir / "live_tradeoffs.png",
            {"names": names, "acc_pct": accs, "latency_ms": tot_lats, "mem_mb": mems, "coverage_pct": covs},
        )

        # 3. Model-switch frequency across policies
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.bar(x, switches, color="tab:purple")
        ax.set_xticks(x, labels=names, rotation=30, ha="right")
        ax.set_ylabel("Model Switch Count")
        ax.set_title("Model Switching Frequency Across Live Policies")
        ax.grid(axis="y", alpha=0.3)
        paths["live_switch_frequency"] = _save_plot(
            fig,
            plots_dir / "live_switch_frequency.png",
            {"names": names, "switch_counts": switches},
        )

    # 4. Predicted vs Actual Latency & Private Memory + Resource Timeline
    pred_l = [r["predicted_latency_ms"] for r in all_records if r.get("predicted_latency_ms") is not None and r.get("inference_runtime_ms") is not None]
    obs_l = [r["inference_runtime_ms"] for r in all_records if r.get("predicted_latency_ms") is not None and r.get("inference_runtime_ms") is not None]
    pred_m = [r["predicted_memory_mb"] for r in all_records if r.get("predicted_memory_mb") is not None and r.get("sampled_peak_process_tree_private_mb") is not None]
    obs_m = [r["sampled_peak_process_tree_private_mb"] for r in all_records if r.get("predicted_memory_mb") is not None and r.get("sampled_peak_process_tree_private_mb") is not None]
    if pred_l or pred_m:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        if pred_l:
            axes[0].scatter(obs_l, pred_l, alpha=0.6, s=24)
            lim = max(100.0, float(max(max(obs_l), max(pred_l)))) * 1.05
            axes[0].plot([0, lim], [0, lim], linestyle="--", color="red")
            axes[0].set_title("Live Predicted vs Observed Inference Latency")
            axes[0].set_xlabel("Actual Inference Latency (ms)")
            axes[0].set_ylabel("Predicted Latency (ms)")
            axes[0].grid(alpha=0.3)
        if pred_m:
            axes[1].scatter(obs_m, pred_m, alpha=0.6, s=24, color="tab:purple")
            hi = max(100.0, float(max(max(obs_m), max(pred_m)))) * 1.05
            lo = min(float(min(obs_m)), float(min(pred_m))) * 0.9
            axes[1].plot([lo, hi], [lo, hi], linestyle="--", color="red")
            axes[1].set_title("Live Predicted vs Observed Private RAM")
            axes[1].set_xlabel("Actual Private RAM (MB)")
            axes[1].set_ylabel("Predicted Private RAM (MB)")
            axes[1].grid(alpha=0.3)
        paths["live_pred_vs_obs"] = _save_plot(
            fig,
            plots_dir / "live_pred_vs_obs.png",
            {"pred_lat": pred_l, "obs_lat": obs_l, "pred_mem": pred_m, "obs_mem": obs_m},
        )

    # 5. RAM Utilization Over Request Sequence + Cache Hit vs Miss
    rams_seq = [r.get("sampled_peak_system_ram_mb") for r in all_records if r.get("sampled_peak_system_ram_mb") is not None]
    priv_seq = [r.get("sampled_peak_process_tree_private_mb") for r in all_records if r.get("sampled_peak_process_tree_private_mb") is not None]
    if rams_seq:
        fig, ax = plt.subplots(figsize=(10, 4.0))
        ax.plot(range(len(rams_seq)), rams_seq, label="Sampled Peak System RAM (MB)", linewidth=1.6)
        if len(priv_seq) == len(rams_seq):
            ax.plot(range(len(priv_seq)), priv_seq, label="Sampled Peak Private Process Tree (MB)", linewidth=1.6)
        ax.set_xlabel("Request Index")
        ax.set_ylabel("Memory (MB)")
        ax.set_title("Live Resource Utilization Over Benchmark Sequence")
        ax.grid(alpha=0.3)
        ax.legend()
        paths["live_resource_timeline"] = _save_plot(
            fig,
            plots_dir / "live_resource_timeline.png",
            {"system_ram_mb": rams_seq, "private_ram_mb": priv_seq},
        )

    if workload_summaries:
        cold_warm = workload_summaries.get("cold_vs_warm") or {}
        cache_cmp = workload_summaries.get("cache_hit_vs_miss") or {}
        q_delays = workload_summaries.get("concurrent_queue_delays_ms") or []
        if cold_warm or cache_cmp or q_delays:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
            if cold_warm:
                lbls = list(cold_warm.keys())
                vals = [cold_warm[k] or 0.0 for k in lbls]
                axes[0].bar(lbls, vals, color=["coral", "seagreen"][: len(lbls)])
                axes[0].set_title("Cold vs Warm Total Latency")
                axes[0].set_ylabel("Mean Latency (ms)")
                axes[0].grid(axis="y", alpha=0.3)
            if cache_cmp:
                lbls = list(cache_cmp.keys())
                vals = [cache_cmp[k] or 0.0 for k in lbls]
                axes[1].bar(lbls, vals, color=["orange", "royalblue"][: len(lbls)])
                axes[1].set_title("Embedding Cache Miss vs Hit")
                axes[1].set_ylabel("Routing Overhead (ms)")
                axes[1].grid(axis="y", alpha=0.3)
            if q_delays:
                axes[2].bar(range(len(q_delays)), q_delays, color="teal")
                axes[2].set_title("Concurrent Workload Queue Delays")
                axes[2].set_xlabel("Concurrent Request Index")
                axes[2].set_ylabel("Queue Wait (ms)")
                axes[2].grid(axis="y", alpha=0.3)
            paths["live_workloads_breakdown"] = _save_plot(
                fig,
                plots_dir / "live_workloads_breakdown.png",
                workload_summaries,
            )

    return paths
