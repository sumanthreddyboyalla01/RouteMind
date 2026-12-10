"""Phase 7 statistical evaluation: Wilson CIs, Holm-Bonferroni, paired bootstrap, non-inferiority, Pareto."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Optional, Sequence


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment."""
    m = len(p_values)
    if m == 0:
        return {}
    sorted_items = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, raw_p) in enumerate(sorted_items):
        adj = min(1.0, float(raw_p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[name] = round(running_max, 6)
    return adjusted


def paired_bootstrap_diff_ci(
    pairs: Sequence[tuple[float, float]],
    n_boot: int = 2000,
    seed: int = 7007,
    cluster_ids: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Compute paired (or cluster-grouped) bootstrap 95% CI on mean(A - B) over matched items."""
    if cluster_ids is not None and len(cluster_ids) == len(pairs):
        valid_pairs = [(float(a), float(b), str(cid)) for (a, b), cid in zip(pairs, cluster_ids) if a is not None and b is not None]
        n = len(valid_pairs)
        if n == 0:
            return {"n": 0, "clusters": 0, "mean_diff": None, "ci95": [None, None]}
        clusters: dict[str, list[float]] = {}
        for a, b, cid in valid_pairs:
            clusters.setdefault(cid, []).append(a - b)
        c_keys = list(clusters.keys())
        nc = len(c_keys)
        obs_diff = statistics.mean(a - b for a, b, _ in valid_pairs)
        rng = random.Random(seed)
        boot_means: list[float] = []
        for _ in range(n_boot):
            drawn = [clusters[c_keys[rng.randrange(nc)]] for _ in range(nc)]
            flat = [d for grp in drawn for d in grp]
            boot_means.append(statistics.mean(flat))
        boot_means.sort()
        lo = boot_means[int(0.025 * (n_boot - 1))]
        hi = boot_means[int(0.975 * (n_boot - 1))]
        return {
            "n": n,
            "clusters": nc,
            "clustered_bootstrap": True,
            "mean_diff": round(obs_diff, 3),
            "ci95": [round(lo, 3), round(hi, 3)],
        }

    valid = [(float(a), float(b)) for a, b in pairs if a is not None and b is not None]
    n = len(valid)
    if n == 0:
        return {"n": 0, "mean_diff": None, "ci95": [None, None]}
    diffs = [a - b for a, b in valid]
    obs_diff = statistics.mean(diffs)
    rng = random.Random(seed)
    boot_means = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(statistics.mean(sample))
    boot_means.sort()
    lo = boot_means[int(0.025 * (n_boot - 1))]
    hi = boot_means[int(0.975 * (n_boot - 1))]
    return {
        "n": n,
        "mean_diff": round(obs_diff, 3),
        "ci95": [round(lo, 3), round(hi, 3)],
    }


def paired_accuracy_non_inferiority(
    pairs_correct_cand_vs_ref: Sequence[tuple[int, int]],
    margin: float = -0.05,
    n_boot: int = 2000,
    seed: int = 7007,
    cluster_ids: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Evaluate paired difference (cand - ref) against pre-registered non-inferiority margin."""
    n = len(pairs_correct_cand_vs_ref)
    if n == 0:
        return {"n": 0, "delta_pp": None, "ci95_pp": [None, None], "non_inferior_at_margin": None}
    diffs = [float(a) - float(b) for a, b in pairs_correct_cand_vs_ref]
    delta = statistics.mean(diffs)
    rng = random.Random(seed)
    boots: list[float] = []
    clusters_count: Optional[int] = None
    if cluster_ids is not None and len(cluster_ids) == n:
        grp: dict[str, list[float]] = {}
        for d, cid in zip(diffs, cluster_ids):
            grp.setdefault(str(cid), []).append(d)
        c_keys = list(grp.keys())
        clusters_count = len(c_keys)
        for _ in range(n_boot):
            drawn = [v for _i in range(clusters_count) for v in grp[c_keys[rng.randrange(clusters_count)]]]
            boots.append(statistics.mean(drawn))
    else:
        for _ in range(n_boot):
            sample = [diffs[rng.randrange(n)] for _ in range(n)]
            boots.append(statistics.mean(sample))
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    return {
        "n": n,
        "clusters": clusters_count,
        "clustered_bootstrap": clusters_count is not None,
        "margin_pp": round(margin * 100.0, 2),
        "delta_pp": round(delta * 100.0, 2),
        "ci95_pp": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
        "non_inferior_at_margin": bool(lo >= margin),
    }


def compute_pareto_frontier(summaries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate empirical 3D Pareto dominance across (accuracy max, latency min, private_ram min)."""
    valid = [
        s
        for s in summaries
        if s.get("pure_llm_e2e_accuracy") is not None
        and s.get("mean_total_latency_ms") is not None
        and s.get("mean_private_ram_mb") is not None
        and not str(s.get("policy", "")).startswith("offline_oracle")
    ]
    out: list[dict[str, Any]] = []
    for cand in valid:
        dominated_by: list[str] = []
        c_acc = float(cand["pure_llm_e2e_accuracy"])
        c_lat = float(cand["mean_total_latency_ms"])
        c_ram = float(cand["mean_private_ram_mb"])
        for other in valid:
            if other["policy"] == cand["policy"]:
                continue
            o_acc = float(other["pure_llm_e2e_accuracy"])
            o_lat = float(other["mean_total_latency_ms"])
            o_ram = float(other["mean_private_ram_mb"])
            better_or_eq = (o_acc >= c_acc) and (o_lat <= c_lat) and (o_ram <= c_ram)
            strictly_better = (o_acc > c_acc) or (o_lat < c_lat) or (o_ram < c_ram)
            if better_or_eq and strictly_better:
                dominated_by.append(str(other["policy"]))
        out.append({
            "policy": cand["policy"],
            "pure_llm_e2e_accuracy": c_acc,
            "mean_total_latency_ms": c_lat,
            "mean_private_ram_mb": c_ram,
            "pareto_optimal": len(dominated_by) == 0,
            "dominated_by": dominated_by,
        })
    return out


def compute_offline_oracle_summary(
    recs_05b: Sequence[dict[str, Any]],
    recs_15b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute non-deployable offline upper bound strictly over matched real 0.5B/1.5B observations."""
    m05 = {r["item_id"]: r for r in recs_05b if r.get("evaluable_for_accuracy")}
    m15 = {r["item_id"]: r for r in recs_15b if r.get("evaluable_for_accuracy")}
    shared_ids = sorted(set(m05.keys()) & set(m15.keys()))
    if not shared_ids:
        return {"policy": "offline_oracle_upper_bound", "n_evaluable": 0}
    correct = 0
    lats: list[float] = []
    rams: list[float] = []
    both_wrong = 0
    only_05 = 0
    only_15 = 0
    both_ok = 0
    for qid in shared_ids:
        r05, r15 = m05[qid], m15[qid]
        c05 = r05.get("pure_llm_eval_status") == "correct"
        c15 = r15.get("pure_llm_eval_status") == "correct"
        if c05 and c15:
            both_ok += 1
            best = r05 if (r05.get("total_user_latency_ms") or 1e9) <= (r15.get("total_user_latency_ms") or 1e9) else r15
        elif c05:
            only_05 += 1
            best = r05
        elif c15:
            only_15 += 1
            best = r15
        else:
            both_wrong += 1
            best = r05 if (r05.get("total_user_latency_ms") or 1e9) <= (r15.get("total_user_latency_ms") or 1e9) else r15
        if c05 or c15:
            correct += 1
        if best.get("total_user_latency_ms") is not None:
            lats.append(float(best["total_user_latency_ms"]))
        if best.get("sampled_peak_process_tree_private_mb") is not None:
            rams.append(float(best["sampled_peak_process_tree_private_mb"]))
    n = len(shared_ids)
    return {
        "policy": "offline_oracle_upper_bound [NON-DEPLOYABLE]",
        "n_evaluable": n,
        "pure_llm_e2e_accuracy": round(correct / n, 4),
        "pure_llm_ci95": list(wilson_ci(correct, n)),
        "mean_total_latency_ms": round(statistics.mean(lats), 2) if lats else None,
        "mean_private_ram_mb": round(statistics.mean(rams), 2) if rams else None,
        "agreement_breakdown": {
            "both_correct": both_ok,
            "only_0.5b_correct": only_05,
            "only_1.5b_correct": only_15,
            "both_incorrect": both_wrong,
        },
    }
