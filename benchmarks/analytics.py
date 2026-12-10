"""Cross-model empirical analytics, offline oracle analysis, and SVG plot generation."""

from __future__ import annotations

import html
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

from backend.datasets.schema import DatasetSample
from backend.evaluation.labels import (
    ModelPerformanceLabel,
    RoutingTargetRecord,
    compute_pareto_frontier,
)
from benchmarks.reporting import compute_percentile


def wilson_confidence_interval(
    successes: int, total: int, z: float = 1.96
) -> tuple[Optional[float], Optional[float]]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return None, None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _mean_or_none(vals: list[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in vals if v is not None]
    return statistics.mean(present) if present else None


def _median_or_none(vals: list[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in vals if v is not None]
    return statistics.median(present) if present else None


def compute_cross_model_analytics(
    labels: list[ModelPerformanceLabel],
    targets: list[RoutingTargetRecord],
    samples_by_id: dict[str, DatasetSample],
) -> dict[str, Any]:
    """Compute comprehensive cross-model, disagreement, Pareto, and offline oracle metrics."""
    by_model: dict[str, list[ModelPerformanceLabel]] = defaultdict(list)
    for lbl in labels:
        by_model[lbl.model_id].append(lbl)

    model_summaries: dict[str, Any] = {}
    pareto_inputs: list[dict[str, Any]] = []

    for model_id, m_labels in sorted(by_model.items()):
        total = len(m_labels)
        completed = [l for l in m_labels if l.response_status == "completed"]
        failed = [l for l in m_labels if l.response_status != "completed"]
        timeouts = [l for l in m_labels if l.response_status == "timeout"]
        evaluable = [l for l in completed if l.correctness_score is not None]
        correct = [l for l in evaluable if l.correctness_score == 1.0]

        acc = (len(correct) / len(evaluable)) if evaluable else None
        ci_lo, ci_hi = wilson_confidence_interval(len(correct), len(evaluable))
        lats = [float(l.inference_latency_ms) for l in completed if l.inference_latency_ms is not None]
        mean_lat = statistics.mean(lats) if lats else None
        med_lat = statistics.median(lats) if lats else None
        p95_lat = compute_percentile(lats, 95.0)
        mean_tps = _mean_or_none([l.tokens_per_second for l in completed])
        mean_ttft = _mean_or_none([l.time_to_first_token_ms for l in completed])
        mean_ram = _mean_or_none([l.sampled_peak_ram_mb for l in m_labels])
        max_ram = max(
            [float(l.sampled_peak_ram_mb) for l in m_labels if l.sampled_peak_ram_mb is not None],
            default=None,
        )

        # Category breakdown
        cat_buckets: dict[str, list[ModelPerformanceLabel]] = defaultdict(list)
        for l in m_labels:
            cat = samples_by_id[l.sample_id].task_category if l.sample_id in samples_by_id else "unknown"
            cat_buckets[cat].append(l)
        by_cat: dict[str, Any] = {}
        for cat, c_lbls in sorted(cat_buckets.items()):
            c_eval = [x for x in c_lbls if x.response_status == "completed" and x.correctness_score is not None]
            c_corr = [x for x in c_eval if x.correctness_score == 1.0]
            c_lats = [float(x.inference_latency_ms) for x in c_lbls if x.inference_latency_ms is not None]
            by_cat[cat] = {
                "total": len(c_lbls),
                "evaluable": len(c_eval),
                "correct": len(c_corr),
                "accuracy": (len(c_corr) / len(c_eval)) if c_eval else None,
                "mean_latency_ms": statistics.mean(c_lats) if c_lats else None,
            }

        # Prompt length bucket breakdown
        len_buckets: dict[str, list[ModelPerformanceLabel]] = defaultdict(list)
        for l in completed:
            plen = samples_by_id[l.sample_id].prompt_length if l.sample_id in samples_by_id else 0
            if plen < 150:
                bucket = "short (<150 chars)"
            elif plen <= 350:
                bucket = "medium (150-350 chars)"
            else:
                bucket = "long (>350 chars)"
            len_buckets[bucket].append(l)

        by_len = {}
        for bname, blbls in sorted(len_buckets.items()):
            b_lats = [float(x.inference_latency_ms) for x in blbls if x.inference_latency_ms is not None]
            b_eval = [x for x in blbls if x.correctness_score is not None]
            b_corr = [x for x in b_eval if x.correctness_score == 1.0]
            by_len[bname] = {
                "count": len(blbls),
                "mean_latency_ms": statistics.mean(b_lats) if b_lats else None,
                "accuracy": (len(b_corr) / len(b_eval)) if b_eval else None,
            }

        model_summaries[model_id] = {
            "total_observations": total,
            "completed_count": len(completed),
            "failed_count": len(failed),
            "timeout_count": len(timeouts),
            "evaluable_count": len(evaluable),
            "correct_count": len(correct),
            "accuracy": acc,
            "accuracy_ci95_low": ci_lo,
            "accuracy_ci95_high": ci_hi,
            "end_to_end_success_rate": (len(completed) / total) if total > 0 else 0.0,
            "failure_rate": (len(failed) / total) if total > 0 else 0.0,
            "timeout_rate": (len(timeouts) / total) if total > 0 else 0.0,
            "mean_latency_ms": mean_lat,
            "median_latency_ms": med_lat,
            "p95_latency_ms": p95_lat,
            "latency_sample_count": len(lats),
            "mean_tokens_per_second": mean_tps,
            "mean_ttft_ms": mean_ttft,
            "mean_sampled_peak_ram_mb": mean_ram,
            "max_sampled_peak_ram_mb": max_ram,
            "by_category": by_cat,
            "by_prompt_length": by_len,
        }
        pareto_inputs.append(
            {
                "model_id": model_id,
                "correctness_score": acc,
                "latency_ms": mean_lat,
                "resource_mb": mean_ram,
            }
        )

    pareto_models = compute_pareto_frontier(pareto_inputs)

    # Comparable multi-model queries, disagreement analysis, coverage, and offline oracle
    comparable_targets = [t for t in targets if not t.insufficient_evidence]
    model_ids = sorted(by_model.keys())
    pairwise_disagreement: list[dict[str, Any]] = []
    for idx_a in range(len(model_ids)):
        for idx_b in range(idx_a + 1, len(model_ids)):
            ma, mb = model_ids[idx_a], model_ids[idx_b]
            both_c = only_a = only_b = both_w = n_comp = 0
            for t in comparable_targets:
                oa = t.per_model_observations.get(ma)
                ob = t.per_model_observations.get(mb)
                if not oa or not ob:
                    continue
                if oa.get("correctness_score") is None or ob.get("correctness_score") is None:
                    continue
                n_comp += 1
                ca, cb = bool(oa["is_correct"]), bool(ob["is_correct"])
                if ca and cb:
                    both_c += 1
                elif ca and not cb:
                    only_a += 1
                elif not ca and cb:
                    only_b += 1
                else:
                    both_w += 1
            pairwise_disagreement.append(
                {
                    "model_a": ma,
                    "model_b": mb,
                    "comparable_queries": n_comp,
                    "both_correct": both_c,
                    "only_model_a_correct": only_a,
                    "only_model_b_correct": only_b,
                    "both_incorrect": both_w,
                    "disagreement_rate": ((only_a + only_b) / n_comp) if n_comp > 0 else None,
                    "complementary_coverage": (
                        ((both_c + only_a + only_b) / n_comp) if n_comp > 0 else None
                    ),
                }
            )

    routable = [t for t in comparable_targets if t.target_status == "routable"]
    none_correct = [t for t in comparable_targets if t.target_status == "abstain_none_correct"]
    coverage = (len(routable) / len(comparable_targets)) if comparable_targets else None
    abstention_freq = (len(none_correct) / len(comparable_targets)) if comparable_targets else None

    # Offline Oracle Upper Bound:
    # 1) Answered-only oracle: selects fastest feasible correct model on routable queries only.
    # 2) Full-workload policy with fallback: falls back to latency-first feasible model when none correct.
    answered_latencies: list[float] = []
    answered_selections: Counter[str] = Counter()
    answered_correct = 0
    answered_evaluable = 0

    attempted_latencies: list[float] = []
    fallback_selections: Counter[str] = Counter()
    full_correct = 0
    full_evaluable = 0

    for t in comparable_targets:
        if t.fastest_correct_model is not None:
            ans_obs = t.per_model_observations[t.fastest_correct_model]
            answered_selections[t.fastest_correct_model] += 1
            if ans_obs.get("correctness_score") is not None:
                answered_evaluable += 1
                if ans_obs["is_correct"]:
                    answered_correct += 1
            if ans_obs.get("latency_ms") is not None:
                answered_latencies.append(float(ans_obs["latency_ms"]))

        chosen: Optional[str] = t.fastest_correct_model or t.latency_first_candidate
        if chosen is None:
            continue
        obs = t.per_model_observations[chosen]
        fallback_selections[chosen] += 1
        if obs.get("correctness_score") is not None:
            full_evaluable += 1
            if obs["is_correct"]:
                full_correct += 1
        if obs.get("latency_ms") is not None:
            attempted_latencies.append(float(obs["latency_ms"]))

    oracle_ci_lo, oracle_ci_hi = wilson_confidence_interval(full_correct, full_evaluable)
    full_workload_acc = (full_correct / full_evaluable) if full_evaluable > 0 else None
    answered_acc = (answered_correct / answered_evaluable) if answered_evaluable > 0 else None
    offline_oracle = {
        "note": "Offline oracle upper bound using known experimental outcomes; NOT an implemented intelligent router.",
        "comparable_queries": len(comparable_targets),
        "routable_queries": len(routable),
        "abstain_none_correct_queries": len(none_correct),
        "abstention_frequency": abstention_freq,
        "observed_correct_model_coverage": coverage,
        "oracle_correct_response_coverage": coverage,
        "full_workload_policy_accuracy": full_workload_acc,
        "oracle_accuracy": full_workload_acc,
        "oracle_answered_accuracy": answered_acc,
        "oracle_accuracy_ci95_low": oracle_ci_lo,
        "oracle_accuracy_ci95_high": oracle_ci_hi,
        "oracle_answered_query_mean_latency_ms": (
            statistics.mean(answered_latencies) if answered_latencies else None
        ),
        "oracle_answered_query_median_latency_ms": (
            statistics.median(answered_latencies) if answered_latencies else None
        ),
        "oracle_attempted_query_mean_latency_ms": (
            statistics.mean(attempted_latencies) if attempted_latencies else None
        ),
        "oracle_attempted_query_median_latency_ms": (
            statistics.median(attempted_latencies) if attempted_latencies else None
        ),
        "oracle_mean_latency_ms": (
            statistics.mean(attempted_latencies) if attempted_latencies else None
        ),
        "oracle_median_latency_ms": (
            statistics.median(attempted_latencies) if attempted_latencies else None
        ),
        "oracle_selections_answered_only": dict(answered_selections),
        "oracle_selections_with_fallback": dict(fallback_selections),
        "oracle_model_selections": dict(fallback_selections),
    }

    # Dataset split/category distribution across full corpus
    corpus_cat_counts = dict(
        sorted(Counter(s.task_category for s in samples_by_id.values()).items())
    )
    corpus_split_counts = dict(
        sorted(Counter(s.split for s in samples_by_id.values()).items())
    )

    return {
        "model_summaries": model_summaries,
        "pareto_frontier_models": pareto_models,
        "pairwise_disagreement": pairwise_disagreement,
        "offline_oracle_upper_bound": offline_oracle,
        "corpus_category_distribution": corpus_cat_counts,
        "corpus_split_distribution": corpus_split_counts,
    }


def _svg_accuracy_vs_latency(
    model_summaries: dict[str, Any], pareto_models: list[str], out_path: Path
) -> None:
    points = []
    for m, s in sorted(model_summaries.items()):
        if s["accuracy"] is not None and s["mean_latency_ms"] is not None:
            points.append((m, float(s["mean_latency_ms"]), float(s["accuracy"]) * 100.0))
    if not points:
        return

    w, h = 640, 380
    pad_l, pad_r, pad_t, pad_b = 70, 40, 45, 55
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_x = max(p[1] for p in points) * 1.15 or 100.0
    colors = ["#2563eb", "#16a34a", "#ea580c", "#9333ea"]

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold">Quality vs. Mean Latency (Pareto Frontier Highlighted)</text>',
        f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<text x="{pad_l+plot_w/2}" y="{h-14}" text-anchor="middle" font-family="sans-serif" font-size="12">Mean Latency (ms)</text>',
        f'<text x="20" y="{pad_t+plot_h/2}" text-anchor="middle" font-family="sans-serif" font-size="12" transform="rotate(-90 20 {pad_t+plot_h/2})">Accuracy (%)</text>',
    ]

    for y_pct in (0, 25, 50, 75, 100):
        yy = pad_t + plot_h - (y_pct / 100.0) * plot_h
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+plot_w}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        elems.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#475569">{y_pct}%</text>')

    for idx, (m, lat, acc) in enumerate(points):
        cx = pad_l + (lat / max_x) * plot_w
        cy = pad_t + plot_h - (acc / 100.0) * plot_h
        col = colors[idx % len(colors)]
        is_pareto = m in pareto_models
        ring = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="none" stroke="#f59e0b" stroke-width="2.5"/>' if is_pareto else ""
        elems.append(ring)
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{col}"/>')
        elems.append(
            f'<text x="{cx+10:.1f}" y="{cy+4:.1f}" font-family="sans-serif" font-size="11" fill="#0f172a">{html.escape(m)} ({acc:.1f}%, {lat:.0f}ms)</text>'
        )

    elems.append("</svg>")
    out_path.write_text("\n".join(elems), encoding="utf-8")


def _svg_category_accuracy(model_summaries: dict[str, Any], out_path: Path) -> None:
    models = sorted(model_summaries.keys())
    cats = sorted(
        {c for s in model_summaries.values() for c in s.get("by_category", {}).keys()}
    )
    if not models or not cats:
        return

    w, h = 760, 420
    pad_l, pad_r, pad_t, pad_b = 65, 30, 48, 120
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    colors = ["#2563eb", "#16a34a", "#ea580c", "#9333ea"]

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold">Accuracy by Task Category</text>',
        f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+plot_h}" stroke="#334155" stroke-width="1.5"/>',
    ]

    for y_pct in (0, 25, 50, 75, 100):
        yy = pad_t + plot_h - (y_pct / 100.0) * plot_h
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+plot_w}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        elems.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#475569">{y_pct}%</text>')

    group_w = plot_w / max(len(cats), 1)
    bar_w = min(28.0, (group_w * 0.75) / max(len(models), 1))
    for c_idx, cat in enumerate(cats):
        gx = pad_l + c_idx * group_w + group_w * 0.125
        for m_idx, m in enumerate(models):
            acc = (model_summaries[m]["by_category"].get(cat) or {}).get("accuracy")
            if acc is None:
                continue
            bh = acc * plot_h
            bx = gx + m_idx * (bar_w + 3)
            by = pad_t + plot_h - bh
            col = colors[m_idx % len(colors)]
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}"/>')
        lx = pad_l + c_idx * group_w + group_w / 2.0
        ly = pad_t + plot_h + 14
        elems.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" transform="rotate(-35 {lx:.1f} {ly:.1f})">{html.escape(cat)}</text>'
        )

    for m_idx, m in enumerate(models):
        col = colors[m_idx % len(colors)]
        lx = pad_l + m_idx * 150
        elems.append(f'<rect x="{lx}" y="32" width="12" height="12" fill="{col}"/>')
        elems.append(f'<text x="{lx+16}" y="42" font-family="sans-serif" font-size="11">{html.escape(m)}</text>')

    elems.append("</svg>")
    out_path.write_text("\n".join(elems), encoding="utf-8")


def _svg_latency_vs_prompt_length(
    labels: list[ModelPerformanceLabel],
    samples_by_id: dict[str, DatasetSample],
    out_path: Path,
) -> None:
    pts = []
    for l in labels:
        if l.response_status == "completed" and l.inference_latency_ms is not None and l.sample_id in samples_by_id:
            pts.append((l.model_id, float(samples_by_id[l.sample_id].prompt_length), float(l.inference_latency_ms)))
    if not pts:
        return

    models = sorted({p[0] for p in pts})
    colors = {m: ["#2563eb", "#16a34a", "#ea580c", "#9333ea"][i % 4] for i, m in enumerate(models)}
    w, h = 640, 380
    pad_l, pad_r, pad_t, pad_b = 70, 35, 45, 55
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_x = max(p[1] for p in pts) * 1.08 or 100.0
    max_y = max(p[2] for p in pts) * 1.1 or 100.0

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold">Latency vs. Prompt Length</text>',
        f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<text x="{pad_l+plot_w/2}" y="{h-14}" text-anchor="middle" font-family="sans-serif" font-size="12">Prompt Length (characters)</text>',
        f'<text x="20" y="{pad_t+plot_h/2}" text-anchor="middle" font-family="sans-serif" font-size="12" transform="rotate(-90 20 {pad_t+plot_h/2})">Latency (ms)</text>',
    ]
    for m, plen, lat in pts:
        cx = pad_l + (plen / max_x) * plot_w
        cy = pad_t + plot_h - (lat / max_y) * plot_h
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{colors[m]}" fill-opacity="0.75"/>')

    for i, m in enumerate(models):
        lx = pad_l + i * 150
        elems.append(f'<circle cx="{lx+6}" cy="38" r="5" fill="{colors[m]}"/>')
        elems.append(f'<text x="{lx+16}" y="42" font-family="sans-serif" font-size="11">{html.escape(m)}</text>')

    elems.append("</svg>")
    out_path.write_text("\n".join(elems), encoding="utf-8")


def _svg_dataset_distribution(cat_dist: dict[str, int], out_path: Path) -> None:
    if not cat_dist:
        return
    cats = sorted(cat_dist.keys())
    max_v = max(cat_dist.values()) or 1
    w, h = 720, 380
    pad_l, pad_r, pad_t, pad_b = 60, 30, 45, 115
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    bar_step = plot_w / len(cats)
    bar_w = bar_step * 0.65

    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2}" y="24" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold">Phase 2 Corpus Category Distribution</text>',
        f'<line x1="{pad_l}" y1="{pad_t+plot_h}" x2="{pad_l+plot_w}" y2="{pad_t+plot_h}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+plot_h}" stroke="#334155" stroke-width="1.5"/>',
    ]
    for i, c in enumerate(cats):
        cnt = cat_dist[c]
        bh = (cnt / max_v) * plot_h
        bx = pad_l + i * bar_step + (bar_step - bar_w) / 2.0
        by = pad_t + plot_h - bh
        elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="#3b82f6"/>')
        elems.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10">{cnt}</text>')
        lx = bx + bar_w / 2.0
        ly = pad_t + plot_h + 14
        elems.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" transform="rotate(-35 {lx:.1f} {ly:.1f})">{html.escape(c)}</text>')
    elems.append("</svg>")
    out_path.write_text("\n".join(elems), encoding="utf-8")


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def _fmt_num(val: Optional[float], suffix: str = "") -> str:
    return f"{val:.2f}{suffix}" if val is not None else "N/A"


def render_analytics_markdown(analytics: dict[str, Any], plot_paths: dict[str, str]) -> str:
    lines = [
        "# RouteMind Phase 2 Cross-Model Empirical Analytics",
        "",
        "## 1. Model Accuracy, Latency, Throughput & Resource Comparison",
        "",
        "| Model | Evaluable / Total | Accuracy (95% Wilson CI) | Success Rate | Failure Rate | Mean Latency | Median Latency | P95 Latency (n) | Mean Tok/s | Mean TTFT | Mean Peak RAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, s in sorted(analytics["model_summaries"].items()):
        ci_str = (
            f"[{s['accuracy_ci95_low']*100:.1f}%, {s['accuracy_ci95_high']*100:.1f}%]"
            if s["accuracy_ci95_low"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{m}` | {s['evaluable_count']}/{s['total_observations']} | "
            f"{_fmt_pct(s['accuracy'])} {ci_str} | "
            f"{_fmt_pct(s['end_to_end_success_rate'])} | "
            f"{_fmt_pct(s['failure_rate'])} | "
            f"{_fmt_num(s['mean_latency_ms'], ' ms')} | "
            f"{_fmt_num(s['median_latency_ms'], ' ms')} | "
            f"{_fmt_num(s['p95_latency_ms'], ' ms')} (n={s['latency_sample_count']}) | "
            f"{_fmt_num(s['mean_tokens_per_second'], ' tok/s')} | "
            f"{_fmt_num(s['mean_ttft_ms'], ' ms')} | "
            f"{_fmt_num(s['mean_sampled_peak_ram_mb'], ' MB')} |"
        )

    lines.extend(
        [
            "",
            f"- **Pareto Frontier Models (Quality vs. Latency vs. Memory)**: {', '.join(f'`{m}`' for m in analytics['pareto_frontier_models']) or 'None'}",
            "",
            "## 2. Pairwise Model Disagreement & Complementary Error Analysis",
            "",
            "| Model A | Model B | Comparable Queries | Both Correct | Only A Correct | Only B Correct | Both Wrong | Disagreement Rate | Complementary Coverage |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in analytics.get("pairwise_disagreement", []):
        lines.append(
            f"| `{row['model_a']}` | `{row['model_b']}` | {row['comparable_queries']} | "
            f"{row['both_correct']} | {row['only_model_a_correct']} | {row['only_model_b_correct']} | "
            f"{row['both_incorrect']} | {_fmt_pct(row['disagreement_rate'])} | {_fmt_pct(row['complementary_coverage'])} |"
        )

    orc = analytics["offline_oracle_upper_bound"]
    lines.extend(
        [
            "",
            "## 3. Offline Oracle-Routing Upper Bound",
            f"> **Important**: {orc['note']}",
            "",
            f"- **Comparable Queries**: {orc['comparable_queries']}",
            f"- **Routable (>=1 Feasible Correct Model)**: {orc['routable_queries']} (Observed coverage: {_fmt_pct(orc['observed_correct_model_coverage'])})",
            f"- **Abstain (No Correct Model)**: {orc['abstain_none_correct_queries']} (Abstention frequency: {_fmt_pct(orc.get('abstention_frequency'))})",
            f"- **Full-Workload Oracle Policy Accuracy (with fallback)**: {_fmt_pct(orc['oracle_accuracy'])} (95% CI: [{_fmt_pct(orc['oracle_accuracy_ci95_low'])}, {_fmt_pct(orc['oracle_accuracy_ci95_high'])}])",
            f"- **Oracle Answered-Only Accuracy / Mean / Median Latency**: {_fmt_pct(orc.get('oracle_answered_accuracy'))} / {_fmt_num(orc.get('oracle_answered_query_mean_latency_ms'), ' ms')} / {_fmt_num(orc.get('oracle_answered_query_median_latency_ms'), ' ms')}",
            f"- **Oracle Attempted (with Fallback) Mean / Median Latency**: {_fmt_num(orc.get('oracle_attempted_query_mean_latency_ms'), ' ms')} / {_fmt_num(orc.get('oracle_attempted_query_median_latency_ms'), ' ms')}",
            f"- **Oracle Selections (Answered-Only)**: `{orc.get('oracle_selections_answered_only')}`",
            f"- **Oracle Selections (With Fallback)**: `{orc.get('oracle_selections_with_fallback')}`",
            "",
            "## 4. Generated Visualizations",
        ]
    )
    for name, p in sorted(plot_paths.items()):
        lines.append(f"- `{name}`: `{p}`")

    lines.append("")
    return "\n".join(lines)


def write_analytics_report(
    labels: list[ModelPerformanceLabel],
    targets: list[RoutingTargetRecord],
    samples_by_id: dict[str, DatasetSample],
    output_dir: Path,
) -> dict[str, Any]:
    """Generate JSON analytics summary, SVG plots, and Markdown analytics report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    analytics = compute_cross_model_analytics(labels, targets, samples_by_id)

    plot_paths: dict[str, str] = {}
    p1 = plots_dir / "accuracy_vs_latency.svg"
    _svg_accuracy_vs_latency(analytics["model_summaries"], analytics["pareto_frontier_models"], p1)
    if p1.exists():
        plot_paths["accuracy_vs_latency"] = str(p1)

    p2 = plots_dir / "category_accuracy.svg"
    _svg_category_accuracy(analytics["model_summaries"], p2)
    if p2.exists():
        plot_paths["category_accuracy"] = str(p2)

    p3 = plots_dir / "latency_vs_prompt_length.svg"
    _svg_latency_vs_prompt_length(labels, samples_by_id, p3)
    if p3.exists():
        plot_paths["latency_vs_prompt_length"] = str(p3)

    p4 = plots_dir / "dataset_distribution.svg"
    _svg_dataset_distribution(analytics["corpus_category_distribution"], p4)
    if p4.exists():
        plot_paths["dataset_distribution"] = str(p4)

    summary_path = output_dir / "analytics_summary.json"
    summary_path.write_text(json.dumps(analytics, indent=2), encoding="utf-8")

    md_path = output_dir / "analytics_report.md"
    md_path.write_text(
        render_analytics_markdown(analytics, plot_paths), encoding="utf-8"
    )

    return {
        "analytics": analytics,
        "summary_json": str(summary_path),
        "report_md": str(md_path),
        "plots": plot_paths,
    }
