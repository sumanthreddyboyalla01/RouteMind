"""Task Y: Generate publication-quality Phase 7 plots + machine-readable JSON datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_fig_and_data(fig: Any, out_dir: Path, stem: str, data_payload: dict[str, Any]) -> dict[str, str]:
    png_path = out_dir / f"{stem}.png"
    json_path = out_dir / f"{stem}.data.json"
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    json_path.write_text(json.dumps(data_payload, indent=2), encoding="utf-8")
    return {"png": str(png_path), "data": str(json_path)}


def generate_all_phase7_plots(
    final_eval_path: Path = Path("results/phase7_final_eval/summary.json"),
    cache_mix_path: Path = Path("results/phase7_cache_workloads.json"),
    cache_adv_path: Path = Path("results/phase7_cache_adversarial.json"),
    emb_ablation_path: Path = Path("results/phase7_embedding_ablation.json"),
    serving_path: Path = Path("results/phase7_serving_benchmark.json"),
    output_dir: Path = Path("results/phase7_final_eval/plots"),
) -> list[dict[str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, str]] = []

    if final_eval_path.exists():
        fe = json.loads(final_eval_path.read_text(encoding="utf-8"))
        summaries = fe.get("policy_summaries", [])
        pareto = {p["policy"]: p["pareto_optimal"] for p in fe.get("pareto_frontier", [])}
        oracle = fe.get("offline_oracle") or {}

        # 1. Final Policy Accuracy Comparison + Wilson 95% CIs
        policies = [s["policy"] for s in summaries]
        accs = [(s["pure_llm_e2e_accuracy"] or 0.0) * 100.0 for s in summaries]
        lo_errs = [max(0.0, (s["pure_llm_e2e_accuracy"] - s["pure_llm_ci95"][0]) * 100.0) if s.get("pure_llm_ci95") and s["pure_llm_ci95"][0] is not None else 0.0 for s in summaries]
        hi_errs = [max(0.0, (s["pure_llm_ci95"][1] - s["pure_llm_e2e_accuracy"]) * 100.0) if s.get("pure_llm_ci95") and s["pure_llm_ci95"][1] is not None else 0.0 for s in summaries]

        fig, ax = plt.subplots(figsize=(9, 4.8))
        x = np.arange(len(policies))
        colors = ["#6366f1" if pareto.get(p) else "#64748b" for p in policies]
        ax.bar(x, accs, yerr=[lo_errs, hi_errs], capsize=4, color=colors, alpha=0.9)
        if oracle.get("pure_llm_e2e_accuracy") is not None:
            o_val = oracle["pure_llm_e2e_accuracy"] * 100.0
            ax.axhline(o_val, color="#10b981", linestyle="--", linewidth=1.4, label=f"Offline Oracle Upper Bound ({o_val:.1f}%)")
            ax.legend(fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(policies, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Pure-LLM E2E Accuracy (%)")
        ax.set_title(f"Phase 7 Final Evaluation Accuracy with 95% Wilson CIs (n={summaries[0]['n_evaluable']} obj)")
        ax.grid(axis="y", alpha=0.25)
        generated.append(_save_fig_and_data(fig, output_dir, "01_final_accuracy_comparison", {
            "provenance": "Phase 7 Final Independent Evaluation",
            "policies": policies, "pure_llm_accuracy_pct": accs, "oracle_pct": oracle.get("pure_llm_e2e_accuracy"),
        }))

        # 2. Pareto Trade-offs: Accuracy vs Latency & Accuracy vs Private RAM + Switch Counts
        lats = [s["mean_total_latency_ms"] or 0.0 for s in summaries]
        rams = [s["mean_private_ram_mb"] or 0.0 for s in summaries]
        switches = [s["total_switches"] for s in summaries]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for p, acc, lat, ram in zip(policies, accs, lats, rams):
            mk = "*" if pareto.get(p) else "o"
            sz = 140 if pareto.get(p) else 70
            clr = "#10b981" if pareto.get(p) else "#6366f1"
            ax1.scatter(lat, acc, marker=mk, s=sz, color=clr)
            ax1.annotate(p, (lat, acc), fontsize=7, xytext=(4, 4), textcoords="offset points")
            ax2.scatter(ram, acc, marker=mk, s=sz, color=clr)
            ax2.annotate(p, (ram, acc), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax1.set_xlabel("Mean End-to-End Latency (ms)")
        ax1.set_ylabel("Pure-LLM Accuracy (%)")
        ax1.set_title("Accuracy vs. User-Perceived Latency (★ Pareto Optimal)")
        ax1.grid(alpha=0.25)
        ax2.set_xlabel("Mean Ollama Process-Tree Private RAM (MB)")
        ax2.set_ylabel("Pure-LLM Accuracy (%)")
        ax2.set_title("Accuracy vs. Private Memory (★ Pareto Optimal)")
        ax2.grid(alpha=0.25)
        generated.append(_save_fig_and_data(fig, output_dir, "02_pareto_tradeoffs", {
            "policies": policies, "accuracy_pct": accs, "mean_latency_ms": lats, "mean_private_ram_mb": rams, "pareto_optimal": [pareto.get(p, False) for p in policies],
        }))

        # 3. Model Switches & Recovery Gains
        recs = [s["recovered_count"] for s in summaries]
        dmgs = [s["damaged_count"] for s in summaries]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
        ax1.bar(x, switches, color="#f59e0b")
        ax1.set_xticks(x)
        ax1.set_xticklabels(policies, rotation=22, ha="right", fontsize=8)
        ax1.set_ylabel("Total Model Switches")
        ax1.set_title("Model Switch Count by Strategy")
        ax1.grid(axis="y", alpha=0.25)
        ax2.bar(x - 0.18, recs, width=0.35, color="#10b981", label="Recovered Incorrect")
        ax2.bar(x + 0.18, dmgs, width=0.35, color="#ef4444", label="Damaged Correct")
        ax2.set_xticks(x)
        ax2.set_xticklabels(policies, rotation=22, ha="right", fontsize=8)
        ax2.set_ylabel("Query Count")
        ax2.set_title("Bounded Recovery Gains vs. Regressions")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.25)
        generated.append(_save_fig_and_data(fig, output_dir, "03_switches_and_recovery", {
            "policies": policies, "switches": switches, "recovered": recs, "damaged": dmgs,
        }))

    # 4. Cache Repeat-Mix Scaling & Adversarial Validation
    if cache_mix_path.exists() or cache_adv_path.exists():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
        payload: dict[str, Any] = {}
        if cache_mix_path.exists():
            cm = json.loads(cache_mix_path.read_text(encoding="utf-8")).get("mix_workloads", [])
            rates = [int(m["repeat_rate"] * 100) for m in cm]
            means = [m["mean_latency_ms"] for m in cm]
            p95s = [m["p95_latency_ms"] for m in cm]
            ax1.plot(rates, means, marker="o", label="Mean Latency (ms)", color="#6366f1")
            ax1.plot(rates, p95s, marker="s", linestyle="--", label="P95 Latency (ms)", color="#14b8a6")
            ax1.set_xlabel("Exact Repeat Rate (%)")
            ax1.set_ylabel("Latency (ms)")
            ax1.set_title("Exact Cache Mix Workload Latency Scaling (n=16/mix)")
            ax1.legend(fontsize=8)
            ax1.grid(alpha=0.25)
            payload["cache_mix"] = cm
        if cache_adv_path.exists():
            ca = json.loads(cache_adv_path.read_text(encoding="utf-8")).get("eval", {})
            vals = [ca.get("equivalent_hit_rate", 0) * 100, ca.get("semantic_cache_precision", 0) * 100, ca.get("false_reuse_rate", 0) * 100]
            lbls = ["Equiv Hit Rate", "Precision", "False Reuse Rate"]
            ax2.bar(lbls, vals, color=["#6366f1", "#10b981", "#ef4444"])
            ax2.set_ylim(0, 108)
            ax2.set_ylabel("Percentage (%)")
            ax2.set_title(f"Held-Out Semantic Adversarial Suite (n={ca.get('n_cases', 0)}, thr={ca.get('threshold')})")
            ax2.grid(axis="y", alpha=0.25)
            payload["cache_adversarial_eval"] = ca
        generated.append(_save_fig_and_data(fig, output_dir, "04_cache_scaling_and_adversarial", payload))

    # 5. Embedding / Router Ablation & Frontend Bundle Optimization
    if emb_ablation_path.exists():
        ea = json.loads(emb_ablation_path.read_text(encoding="utf-8"))
        comps = ea.get("architecture_comparison_frozen_test", [])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
        vnames = [c["variant"].split(" ")[0] for c in comps]
        aucs = [c["test_roc_auc"] for c in comps]
        ax1.bar(vnames, aucs, color=["#6366f1", "#14b8a6", "#f59e0b"])
        ax1.set_ylim(0.5, 0.9)
        ax1.set_ylabel("Held-Out ROC-AUC")
        ax1.set_title("Phase 3 Frozen Test Quality AUC Across Feature Backends")
        ax1.grid(axis="y", alpha=0.25)

        bundle_labels = ["Before (Phase 6 Monolith)", "After (Phase 7 Entry JS)", "Static Demo Entry JS"]
        bundle_kb = [751.49, 229.88, 226.73]
        bundle_gz = [210.54, 71.94, 70.74]
        xb = np.arange(len(bundle_labels))
        ax2.bar(xb - 0.17, bundle_kb, width=0.34, label="Raw JS (kB)", color="#6366f1")
        ax2.bar(xb + 0.17, bundle_gz, width=0.34, label="Gzip JS (kB)", color="#10b981")
        ax2.set_xticks(xb)
        ax2.set_xticklabels(bundle_labels, rotation=15, ha="right", fontsize=8)
        ax2.set_ylabel("Bundle Size (kB)")
        ax2.set_title("Frontend Code-Splitting Entry JS Reduction")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.25)
        generated.append(_save_fig_and_data(fig, output_dir, "05_embedding_ablation_and_bundle", {
            "embedding_ablation": ea,
            "frontend_bundle_kb": {"labels": bundle_labels, "raw_kb": bundle_kb, "gzip_kb": bundle_gz},
        }))

    return generated


if __name__ == "__main__":
    print(json.dumps(generate_all_phase7_plots(), indent=2))
