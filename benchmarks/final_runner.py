"""Phase 7 resumable experimental benchmark suite (dev tuning, frozen eval, cache mix & serving)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from backend.evaluation.dataset import BenchmarkItem
from backend.evaluation.evaluator import evaluate_response
from backend.orchestration.orchestrator import InferenceOrchestrator
from benchmarks.final_workloads import load_phase7_items
from benchmarks.phase7_stats import (
    compute_offline_oracle_summary,
    compute_pareto_frontier,
    holm_bonferroni_adjust,
    paired_accuracy_non_inferiority,
    paired_bootstrap_diff_ci,
    wilson_ci,
)
from training.evaluate import paired_mcnemar_comparison

logger = logging.getLogger(__name__)

# Core prioritized strategies (Task E) + Phase 7 optimized residency/retry variants (Tasks F & G)
DEV_TUNE_POLICIES: list[str] = [
    "always_0.5b",
    "always_1.5b",
    "switching_aware",
    "switching_aware_v2",
    "small_first_same_retry",
]

FINAL_EVAL_POLICIES: list[str] = [
    "always_0.5b",
    "always_1.5b",
    "query_length_heuristic",
    "resident_first",
    "small_first_same_retry",
    "switching_aware_v2",
    "neural_residency_fallback",
]

VERIFIED_POLICIES: frozenset[str] = frozenset(
    {
        "small_first_fallback",
        "small_first_same_retry",
        "small_first_verified",
        "switching_aware_v2",
        "neural_residency_fallback",
        "adaptive",
        "verified",
        "verification_deterministic",
    }
)


def _to_bench_item(it: dict[str, Any]) -> BenchmarkItem:
    cat = it["category"]
    cat_mapped = (
        cat
        if cat in ("arithmetic", "logical_reasoning", "text_classification", "information_extraction", "structured_json_generation", "basic_coding")
        else "logical_reasoning"
    )
    return BenchmarkItem(
        id=it["id"],
        category=cat_mapped,
        prompt=it["prompt"],
        reference_answer=it["reference_answer"],
        verification_spec=it.get("verification_spec") or {},
        evaluation_method=it.get("evaluation_method", "normalized_exact_match"),
        difficulty=it.get("difficulty", "medium"),
        max_tokens=int(it.get("max_tokens", 128)),
        dataset_version="routemind_final_v7",
    )


def _pair_key(pol: str, qid: str) -> str:
    return f"{pol}::{qid}"


def _unload_all(orch: InferenceOrchestrator) -> None:
    for m in ("qwen2.5:0.5b", "qwen2.5:1.5b"):
        try:
            orch.residency.safe_unload(m, reason="phase7_boundary_reset")
        except Exception:
            pass


def _aggregate_policy(policy_name: str, recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    obj = [r for r in recs if r.get("evaluable_for_accuracy")]
    n_tot = len(recs)
    n_obj = len(obj)
    completed = [r for r in recs if r.get("status") == "completed"]
    pure_ok = sum(1 for r in obj if r.get("pure_llm_eval_status") == "correct")
    fin_ok = sum(1 for r in obj if r.get("final_eval_status") == "correct")

    lats = [float(r["total_user_latency_ms"]) for r in recs if r.get("total_user_latency_ms") is not None]
    rams = [float(r["sampled_peak_process_tree_private_mb"]) for r in recs if r.get("sampled_peak_process_tree_private_mb") is not None]
    ver_lats = [float(r["verification_duration_ms"]) for r in recs if r.get("verification_duration_ms") is not None]
    feat_lats = [float(r["feature_extraction_ms"]) for r in recs if r.get("feature_extraction_ms") is not None]
    switches = sum(int(r.get("total_model_switches") or 0) for r in recs)
    recovered = sum(1 for r in obj if r.get("initial_eval_status") == "incorrect" and r.get("final_eval_status") == "correct")
    damaged = sum(1 for r in obj if r.get("initial_eval_status") == "correct" and r.get("final_eval_status") == "incorrect")

    # Open-ended honesty check: unsupported_open_ended queries should report UNCERTAIN/UNSUPPORTED, NEVER VERIFIED
    open_recs = [r for r in recs if r.get("category") == "unsupported_open_ended"]
    open_honest = sum(
        1 for r in open_recs
        if (r.get("final_verification") or {}).get("status") in ("UNCERTAIN", "UNSUPPORTED", None)
    )

    per_q_pure = {r["item_id"]: (r.get("pure_llm_eval_status") == "correct") for r in obj}
    per_q_lat = {r["item_id"]: float(r["total_user_latency_ms"]) for r in obj if r.get("total_user_latency_ms") is not None}
    per_q_ram = {r["item_id"]: float(r["sampled_peak_process_tree_private_mb"]) for r in obj if r.get("sampled_peak_process_tree_private_mb") is not None}

    s_lats = sorted(lats)
    p95 = s_lats[min(len(s_lats) - 1, int(0.95 * (len(s_lats) - 1)))] if s_lats else None

    model_dist: dict[str, int] = {}
    for r in recs:
        m = str(r.get("final_selected_model") or "none")
        model_dist[m] = model_dist.get(m, 0) + 1

    return {
        "policy": policy_name,
        "n_total": n_tot,
        "n_evaluable": n_obj,
        "completion_rate": round(len(completed) / n_tot, 4) if n_tot else None,
        "pure_llm_e2e_accuracy": round(pure_ok / n_obj, 4) if n_obj else None,
        "pure_llm_ci95": list(wilson_ci(pure_ok, n_obj)) if n_obj else [None, None],
        "final_e2e_accuracy": round(fin_ok / n_obj, 4) if n_obj else None,
        "recovered_count": recovered,
        "damaged_count": damaged,
        "mean_total_latency_ms": round(statistics.mean(lats), 2) if lats else None,
        "median_total_latency_ms": round(statistics.median(lats), 2) if lats else None,
        "p95_total_latency_ms": round(p95, 2) if p95 is not None else None,
        "mean_verification_ms": round(statistics.mean(ver_lats), 3) if ver_lats else None,
        "mean_feature_ms": round(statistics.mean(feat_lats), 3) if feat_lats else None,
        "mean_private_ram_mb": round(statistics.mean(rams), 2) if rams else None,
        "peak_private_ram_mb": round(max(rams), 2) if rams else None,
        "total_switches": switches,
        "model_counts": model_dist,
        "unsupported_honest_rate": round(open_honest / len(open_recs), 4) if open_recs else None,
        "_per_q_pure": per_q_pure,
        "_per_q_lat": per_q_lat,
        "_per_q_ram": per_q_ram,
    }


def run_paired_policies(
    *,
    dataset_path: Path,
    policies: Sequence[str],
    output_dir: Path,
    seed: int = 7200,
    limit: Optional[int] = None,
    max_requests: Optional[int] = None,
    max_runtime_seconds: Optional[float] = None,
    reset_residency_between_policies: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    items = load_phase7_items(dataset_path)
    if limit is not None and limit > 0:
        # Stratified sample preserving balanced categories
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_cat.setdefault(it["category"], []).append(it)
        picked: list[dict[str, Any]] = []
        idx = 0
        while len(picked) < limit and any(by_cat.values()):
            for c in sorted(by_cat.keys()):
                if by_cat[c] and len(picked) < limit:
                    picked.append(by_cat[c].pop(0))
            idx += 1
        items = picked

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rec_path = output_dir / "records.jsonl"
    ckpt_path = output_dir / "checkpoint.json"

    cfg = {
        "dataset": str(dataset_path),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "n_items": len(items),
        "policies": list(policies),
        "seed": seed,
        "num_ctx": 1024,
        "temperature": 0.0,
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()

    existing_records: list[dict[str, Any]] = []
    done_keys: set[str] = set()
    if resume and ckpt_path.exists() and rec_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt.get("config_hash") != cfg_hash:
            raise ValueError("Incompatible --resume experiment configuration.")
        for ln in rec_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing_records.append(r)
                done_keys.add(_pair_key(r["policy_name"], r["item_id"]))
    else:
        ckpt_path.write_text(json.dumps({"config_hash": cfg_hash, "config": cfg}, indent=2), encoding="utf-8")
        rec_path.write_text("", encoding="utf-8")

    rng = random.Random(seed)
    ordered_policies = list(policies)
    rng.shuffle(ordered_policies)

    orch = InferenceOrchestrator(
        router_dir=Path("models/router/v1"),
        telemetry_path=None,
        persist_response_cache_default=False,
        semantic_cache_enabled_default=False,
    )
    t_bench_start = time.monotonic()
    executed_this_call = 0
    interrupted_reason: Optional[str] = None

    try:
        # Warm embedding cache consistently before timed policy blocks? Keep natural cold+cached state documented;
        # preload ONLY cached SQLite table read, no model warm leaks between policies!
        for pol in ordered_policies:
            if reset_residency_between_policies:
                _unload_all(orch)
            for it in items:
                if max_requests is not None and executed_this_call >= max_requests:
                    interrupted_reason = f"Reached --max-requests={max_requests}"
                    break
                if max_runtime_seconds is not None and (time.monotonic() - t_bench_start) >= max_runtime_seconds:
                    interrupted_reason = f"Reached --max-runtime-seconds={max_runtime_seconds}"
                    break
                pk = _pair_key(pol, it["id"])
                if pk in done_keys:
                    continue

                ver_mode = "verified" if pol in VERIFIED_POLICIES else "none"
                max_att = 2 if pol in VERIFIED_POLICIES else 1
                max_trans = 0 if pol == "small_first_same_retry" else (1 if pol in VERIFIED_POLICIES else 0)
                resp = orch.generate(
                    query=it["prompt"],
                    policy=pol,
                    timeout_seconds=45.0,
                    max_output_tokens=int(it.get("max_tokens", 96)),
                    num_ctx=1024,
                    temperature=0.0,
                    stream=False,
                    verification_mode=ver_mode,
                    max_attempts=max_att,
                    max_model_transitions=max_trans,
                    use_exact_response_cache=False,
                    use_semantic_response_cache=False,
                    source_text=(it.get("verification_spec") or {}).get("source_text"),
                    allowed_labels=(it.get("verification_spec") or {}).get("allowed_labels"),
                    required_fields=(it.get("verification_spec") or {}).get("required_keys"),
                )

                is_obj = bool(it.get("evaluable_for_accuracy", True))
                if not is_obj:
                    fin_eval_st = "unevaluated"
                    pure_eval_st = "unevaluated"
                elif resp.status == "completed":
                    ev = evaluate_response(_to_bench_item(it), resp.text)
                    fin_eval_st = ev.status
                    pure_eval_st = ev.status if resp.final_source != "deterministic_solver" else "incorrect"
                else:
                    fin_eval_st = "not_run"
                    pure_eval_st = "not_run"

                init_ver_st = (resp.initial_verification or {}).get("status")
                if not is_obj:
                    init_eval_st = "unevaluated"
                elif resp.attempt_count == 1 and resp.final_source == "llm_initial":
                    init_eval_st = pure_eval_st
                else:
                    init_eval_st = "incorrect" if init_ver_st == "INVALID" else pure_eval_st

                row = {
                    "item_id": it["id"],
                    "category": it["category"],
                    "evaluable_for_accuracy": is_obj,
                    "policy_name": pol,
                    "status": resp.status,
                    "initial_selected_model": resp.initial_selected_model or resp.selected_model,
                    "final_selected_model": resp.selected_model,
                    "routing_backend": resp.routing_backend,
                    "final_source": resp.final_source,
                    "attempt_count": resp.attempt_count,
                    "recovery_action": resp.recovery_action,
                    "initial_verification": resp.initial_verification,
                    "final_verification": resp.final_verification,
                    "initial_eval_status": init_eval_st,
                    "pure_llm_eval_status": pure_eval_st,
                    "final_eval_status": fin_eval_st,
                    "total_model_switches": resp.total_model_switches,
                    "is_cold_start": resp.is_cold_start,
                    "total_user_latency_ms": resp.timing.total_user_latency_ms,
                    "inference_runtime_ms": resp.timing.inference_runtime_ms,
                    "model_load_ms": resp.timing.model_load_ms,
                    "feature_extraction_ms": resp.timing.feature_extraction_ms,
                    "verification_duration_ms": resp.timing.verification_duration_ms,
                    "sampled_peak_process_tree_private_mb": resp.actual_resources.sampled_peak_process_tree_private_mb,
                    "error_type": resp.error_type,
                }
                with rec_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                existing_records.append(row)
                done_keys.add(pk)
                executed_this_call += 1
            if interrupted_reason:
                break
    finally:
        orch.shutdown()

    by_pol: dict[str, list[dict[str, Any]]] = {}
    for r in existing_records:
        by_pol.setdefault(r["policy_name"], []).append(r)

    summaries = [_aggregate_policy(p, by_pol.get(p, [])) for p in policies]
    base_15 = next((s for s in summaries if s["policy"] == "always_1.5b"), None)
    base_05 = next((s for s in summaries if s["policy"] == "always_0.5b"), None)

    raw_p_vs_15: dict[str, float] = {}
    for s in summaries:
        if base_15 and s["policy"] != "always_1.5b" and s["n_evaluable"] > 0 and base_15["n_evaluable"] > 0:
            mc15 = paired_mcnemar_comparison(s["_per_q_pure"], base_15["_per_q_pure"])
            s["vs_always_1.5b_mcnemar"] = mc15
            if mc15.get("exact_p_value") is not None:
                raw_p_vs_15[s["policy"]] = float(mc15["exact_p_value"])
            shared = sorted(set(s["_per_q_pure"]) & set(base_15["_per_q_pure"]))
            s["vs_always_1.5b_non_inferiority"] = paired_accuracy_non_inferiority(
                [(int(s["_per_q_pure"][q]), int(base_15["_per_q_pure"][q])) for q in shared],
                margin=-0.05,
            )
            shared_lat = sorted(set(s["_per_q_lat"]) & set(base_15["_per_q_lat"]))
            s["vs_always_1.5b_latency_boot"] = paired_bootstrap_diff_ci(
                [(s["_per_q_lat"][q], base_15["_per_q_lat"][q]) for q in shared_lat]
            )
            shared_ram = sorted(set(s["_per_q_ram"]) & set(base_15["_per_q_ram"]))
            s["vs_always_1.5b_ram_boot"] = paired_bootstrap_diff_ci(
                [(s["_per_q_ram"][q], base_15["_per_q_ram"][q]) for q in shared_ram]
            )
        if base_05 and s["policy"] != "always_0.5b" and s["n_evaluable"] > 0 and base_05["n_evaluable"] > 0:
            s["vs_always_0.5b_mcnemar"] = paired_mcnemar_comparison(s["_per_q_pure"], base_05["_per_q_pure"])

    holm = holm_bonferroni_adjust(raw_p_vs_15)
    for s in summaries:
        if s["policy"] in holm:
            s["vs_always_1.5b_holm_p"] = holm[s["policy"]]

    oracle = compute_offline_oracle_summary(by_pol.get("always_0.5b", []), by_pol.get("always_1.5b", []))
    cleaned = [{k: v for k, v in s.items() if not k.startswith("_")} for s in summaries]
    pareto = compute_pareto_frontier(cleaned)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "execution_order": ordered_policies,
        "interrupted_reason": interrupted_reason,
        "policy_summaries": cleaned,
        "offline_oracle": oracle,
        "pareto_frontier": pareto,
    }
    (output_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_cache_mix_benchmark(output_path: Path = Path("results/phase7_cache_workloads.json")) -> dict[str, Any]:
    """Task H: Measure fresh vs exact-cache mixes (0%, 25%, 50%, 75% repeats) under controlled residency."""
    unique_bank = [
        f"What is {12 + i} plus {5 + (i % 7)}? Reply strictly with the integer."
        for i in range(16)
    ]
    orch = InferenceOrchestrator(
        router_dir=Path("models/router/v1"),
        telemetry_path=None,
        persist_response_cache_default=False,
        semantic_cache_enabled_default=False,
    )
    mix_results: list[dict[str, Any]] = []
    try:
        # Warm qwen2.5:0.5b once so fresh vs hit timings measure runtime vs memory-cache lookup cleanly
        _ = orch.generate(query="What is 2 + 2?", policy="always_0.5b", max_output_tokens=16, use_exact_response_cache=False)
        for repeat_rate in (0.0, 0.25, 0.50, 0.75):
            orch.exact_cache.clear()
            n_total = 16
            n_repeats = int(round(n_total * repeat_rate))
            n_fresh = n_total - n_repeats
            queries = unique_bank[:n_fresh] + [unique_bank[i % max(1, n_fresh)] for i in range(n_repeats)]
            rng = random.Random(7300 + int(repeat_rate * 100))
            # Keep first seed of repeat group early so repeat hit is genuine
            seq = unique_bank[:n_fresh] + sorted(queries[n_fresh:], key=lambda _: rng.random())

            miss_lats: list[float] = []
            hit_lats: list[float] = []
            all_lats: list[float] = []
            for q in seq:
                r = orch.generate(
                    query=q,
                    policy="always_0.5b",
                    max_output_tokens=32,
                    verification_mode="verified",
                    use_exact_response_cache=True,
                )
                lat = float(r.timing.total_user_latency_ms)
                all_lats.append(lat)
                if "hit" in r.response_cache_status:
                    hit_lats.append(lat)
                else:
                    miss_lats.append(lat)

            all_s = sorted(all_lats)
            mix_results.append({
                "repeat_rate": repeat_rate,
                "n_requests": len(seq),
                "cache_hits": len(hit_lats),
                "cache_misses": len(miss_lats),
                "observed_hit_rate": round(len(hit_lats) / len(seq), 4),
                "mean_latency_ms": round(statistics.mean(all_lats), 2),
                "median_latency_ms": round(statistics.median(all_lats), 2),
                "p95_latency_ms": round(all_s[int(0.95 * (len(all_s) - 1))], 2),
                "mean_miss_ms": round(statistics.mean(miss_lats), 2) if miss_lats else None,
                "mean_hit_ms": round(statistics.mean(hit_lats), 3) if hit_lats else None,
            })
    finally:
        orch.shutdown()

    out = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "mix_workloads": mix_results}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_serving_benchmark(output_path: Path = Path("results/phase7_serving_benchmark.json")) -> dict[str, Any]:
    """Task L & Q: Live FastAPI TestClient serving latency, 2/4 concurrency burst, cancellation & 50-req stability."""
    import psutil, os
    from fastapi.testclient import TestClient
    from backend.api.main import create_app

    proc = psutil.Process(os.getpid())
    app = create_app()
    t_init0 = time.perf_counter()
    results: dict[str, Any] = {}
    with TestClient(app) as client:
        init_ms = (time.perf_counter() - t_init0) * 1000.0
        results["startup_init_ms"] = round(init_ms, 2)

        # Warmup endpoints then measure 15 repeated calls
        endpoint_stats: dict[str, Any] = {}
        for ep in ("/api/v1/health", "/api/v1/hardware", "/api/v1/models", "/api/v1/policies", "/api/v1/cache/status", "/api/v1/experiments/phase5_adaptive_eval"):
            _ = client.get(ep)
            lats = []
            for _ in range(15):
                t0 = time.perf_counter()
                r = client.get(ep)
                assert r.status_code == 200
                lats.append((time.perf_counter() - t0) * 1000.0)
            s = sorted(lats)
            endpoint_stats[ep] = {
                "n": len(lats),
                "mean_ms": round(statistics.mean(lats), 2),
                "median_ms": round(statistics.median(lats), 2),
                "p95_ms": round(s[int(0.95 * (len(s) - 1))], 2),
            }
        results["endpoint_latencies"] = endpoint_stats

        # Warm explain latency (10 calls)
        ex_lats = []
        for i in range(10):
            t0 = time.perf_counter()
            re = client.post("/api/v1/inference/explain", json={"query": f"Evaluate (12 * 8) + {i}", "policy": "switching_aware_v2"})
            assert re.status_code == 200
            ex_lats.append((time.perf_counter() - t0) * 1000.0)
        results["explain_10call_mean_ms"] = round(statistics.mean(ex_lats), 2)

        # Concurrency bursts (n=2 and n=4) through single-worker scheduler
        burst_stats: list[dict[str, Any]] = []
        for n_conc in (2, 4):
            def _call_one(idx: int) -> dict[str, Any]:
                t0 = time.perf_counter()
                resp = client.post("/api/v1/inference/generate", json={
                    "query": f"What is {10 + idx} plus {5}? Reply integer only.",
                    "policy": "always_0.5b",
                    "max_output_tokens": 24,
                    "timeout_seconds": 60,
                    "use_exact_response_cache": False,
                })
                return {"status_code": resp.status_code, "wall_ms": (time.perf_counter() - t0) * 1000.0, "json": resp.json()}

            tb0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_conc) as ex:
                outs = list(ex.map(_call_one, range(n_conc)))
            burst_wall = (time.perf_counter() - tb0) * 1000.0
            ok_cnt = sum(1 for o in outs if o["status_code"] == 200 and o["json"].get("status") == "completed")
            q_waits = [float(o["json"]["timing"]["queue_wait_ms"] or 0.0) for o in outs if o["status_code"] == 200]
            burst_stats.append({
                "concurrency": n_conc,
                "completed": ok_cnt,
                "burst_wall_ms": round(burst_wall, 2),
                "mean_queue_wait_ms": round(statistics.mean(q_waits), 2) if q_waits else 0.0,
                "max_queue_wait_ms": round(max(q_waits), 2) if q_waits else 0.0,
            })
        results["concurrency_bursts"] = burst_stats

        # Sustained 50-request bounded stability check (cache enabled mixed 50% repeats on 0.5B)
        rss_start = proc.memory_info().rss / (1024.0 * 1024.0)
        sust_lats: list[float] = []
        sust_ok = 0
        sust_errs = 0
        for i in range(50):
            q = f"What is {12 + (i % 25)} plus 7? Reply integer only."
            r = client.post("/api/v1/inference/generate", json={
                "query": q, "policy": "always_0.5b", "max_output_tokens": 24,
                "timeout_seconds": 45, "use_exact_response_cache": True,
            })
            if r.status_code == 200 and r.json().get("status") == "completed":
                sust_ok += 1
                sust_lats.append(float(r.json()["timing"]["total_user_latency_ms"]))
            else:
                sust_errs += 1
        rss_end = proc.memory_info().rss / (1024.0 * 1024.0)
        s_s = sorted(sust_lats)
        results["sustained_50req"] = {
            "total": 50,
            "completed": sust_ok,
            "errors": sust_errs,
            "mean_ms": round(statistics.mean(sust_lats), 2) if sust_lats else None,
            "p95_ms": round(s_s[int(0.95 * (len(s_s) - 1))], 2) if s_s else None,
            "rss_start_mb": round(rss_start, 2),
            "rss_end_mb": round(rss_end, 2),
            "rss_delta_mb": round(rss_end - rss_start, 2),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.final_runner")
    parser.add_argument("--stage", choices=["dev_pilot", "dev_tune", "final_eval", "cache_mix", "serving"], required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--max-runtime-seconds", type=float, default=None)
    parser.add_argument("--seed", type=int, default=7200)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    if args.stage == "dev_pilot":
        out = args.output_dir or Path("results/phase7_dev_pilot")
        res = run_paired_policies(
            dataset_path=Path("datasets/benchmarks/routemind_final_v7_dev.jsonl"),
            policies=args.policies or DEV_TUNE_POLICIES,
            output_dir=out,
            seed=args.seed,
            limit=args.limit or 11,
            max_requests=args.max_requests,
            max_runtime_seconds=args.max_runtime_seconds,
            resume=not args.no_resume,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=2))
    elif args.stage == "dev_tune":
        out = args.output_dir or Path("results/phase7_dev_tune")
        res = run_paired_policies(
            dataset_path=Path("datasets/benchmarks/routemind_final_v7_dev.jsonl"),
            policies=args.policies or DEV_TUNE_POLICIES,
            output_dir=out,
            seed=args.seed,
            limit=args.limit or 44,
            max_requests=args.max_requests,
            max_runtime_seconds=args.max_runtime_seconds,
            resume=not args.no_resume,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=2))
    elif args.stage == "final_eval":
        out = args.output_dir or Path("results/phase7_final_eval")
        res = run_paired_policies(
            dataset_path=Path("datasets/benchmarks/routemind_final_v7_eval.jsonl"),
            policies=args.policies or FINAL_EVAL_POLICIES,
            output_dir=out,
            seed=args.seed,
            limit=args.limit,
            max_requests=args.max_requests,
            max_runtime_seconds=args.max_runtime_seconds,
            resume=not args.no_resume,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=2))
    elif args.stage == "cache_mix":
        res = run_cache_mix_benchmark()
        print(json.dumps(res, indent=2))
    elif args.stage == "serving":
        res = run_serving_benchmark()
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
