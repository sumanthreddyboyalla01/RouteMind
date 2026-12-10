"""Staged, resumable Phase 5 adaptive verification, fallback & caching benchmark runner (Tasks R, S, U)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from backend.evaluation.evaluator import evaluate_response
from backend.orchestration.orchestrator import InferenceOrchestrator
from benchmarks.adaptive_reporting import aggregate_adaptive_policy_metrics, generate_adaptive_plots
from benchmarks.cache_workloads import run_live_cache_stage
from benchmarks.verification_workloads import (
    build_phase5_corpus,
    load_phase5_items,
    to_benchmark_item,
)
from training.evaluate import paired_mcnemar_comparison

logger = logging.getLogger(__name__)

DEFAULT_STAGE4_POLICIES: list[str] = [
    "always_0.5b",
    "always_1.5b",
    "switching_aware",
    "small_first_verified",
    "small_first_fallback",
    "neural_residency_fallback",
    "adaptive",
]


def _pair_key(policy_name: str, item_id: str) -> str:
    return f"{policy_name}::{item_id}"


def _unload_lightweight(orch: InferenceOrchestrator) -> None:
    for mid in ("qwen2.5:0.5b", "qwen2.5:1.5b"):
        try:
            orch.residency.safe_unload(mid, reason="adaptive_benchmark_boundary")
        except Exception:
            pass


def run_adaptive_benchmark(
    *,
    items: Sequence[dict[str, Any]],
    policies: Sequence[str] = DEFAULT_STAGE4_POLICIES,
    output_dir: Path = Path("results/adaptive_eval_v5"),
    seed: int = 5505,
    timeout_seconds: float = 60.0,
    num_ctx: int = 1024,
    temperature: float = 0.0,
    stream: bool = False,
    resume: bool = True,
    run_cache_stage: bool = True,
    warm_embedding_cache: bool = True,
    exact_cache_for_all: Optional[bool] = None,
) -> dict[str, Any]:
    """Execute bounded resumable Phase 5 benchmark under comparable hardware/cache conditions."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "adaptive_records.jsonl"
    cfg_path = out_dir / "config.json"

    cfg_payload = {
        "policies": list(policies),
        "item_ids": [it["id"] for it in items],
        "seed": seed,
        "timeout_seconds": timeout_seconds,
        "num_ctx": num_ctx,
        "temperature": temperature,
        "stream": stream,
        "warm_embedding_cache": warm_embedding_cache,
        "exact_cache_for_all": exact_cache_for_all,
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    done_keys: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    if resume and cfg_path.exists() and rec_path.exists():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        if saved.get("config_hash") != cfg_hash:
            raise ValueError(f"Incompatible resume config hash in {out_dir}")
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing_records.append(obj)
                done_keys.add(_pair_key(obj["policy_name"], obj["item_id"]))
    else:
        cfg_path.write_text(
            json.dumps({"config_hash": cfg_hash, **cfg_payload, "frozen_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2),
            encoding="utf-8",
        )
        if rec_path.exists():
            rec_path.unlink()

    rng = random.Random(seed)
    ordered_policies = list(policies)
    rng.shuffle(ordered_policies)

    orch = InferenceOrchestrator(
        router_dir=Path("models/router/v1"),
        embedding_cache_path=Path("data/embedding_cache.sqlite"),
        exact_cache_path=out_dir / "exact_cache.sqlite",
        semantic_cache_path=out_dir / "semantic_cache.sqlite",
        telemetry_path=out_dir / "adaptive_telemetry.jsonl",
        performance_registry_path=out_dir / "adaptive_perf_registry.json",
        persist_response_cache_default=False,
        semantic_cache_enabled_default=False,
        log_content=False,
    )

    try:
        # Optional fair cache warmup: pre-populate embedding cache for items so policies don't pay unequal cold MiniLM penalties
        if warm_embedding_cache and orch.predictor is not None:
            orch.predictor.embedding_provider.embed_texts([it["prompt"] for it in items], use_cache=True)

        for p_idx, policy_name in enumerate(ordered_policies):
            _unload_lightweight(orch)
            orch.hardware_manager.invalidate_cache()
            # Clear response cache between policies unless testing repeated hits deliberately
            orch.exact_cache.clear()
            orch.semantic_cache.clear()

            pending = [it for it in items if _pair_key(policy_name, it["id"]) not in done_keys]
            logger.info("Phase 5 policy=%s (%d/%d) pending=%d", policy_name, p_idx + 1, len(ordered_policies), len(pending))

            for it in pending:
                use_exact = exact_cache_for_all if exact_cache_for_all is not None else (policy_name in ("adaptive", "cache_enabled_adaptive"))
                resp = orch.generate(
                    query=it["prompt"],
                    policy=policy_name,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=int(it.get("max_tokens", 64)),
                    num_ctx=num_ctx,
                    temperature=temperature,
                    stream=stream,
                    source_text=it.get("source_text"),
                    required_fields=it.get("required_fields") or [],
                    expected_json_schema=it.get("expected_json_schema"),
                    allowed_labels=it.get("allowed_labels") or [],
                    use_exact_response_cache=use_exact,
                    use_semantic_response_cache=False,
                    namespace=f"bench_{policy_name}",
                )

                # Evaluate both final answer AND attempt #1 cleanly on identical evaluable denominator
                if it.get("reference_answer") is None:
                    fin_eval_status = "unevaluated"
                elif resp.status == "completed":
                    bench_item = to_benchmark_item(it)
                    ev_fin = evaluate_response(bench_item, resp.text)
                    fin_eval_status = ev_fin.status
                else:
                    fin_eval_status = "not_run"

                if fin_eval_status == "unevaluated":
                    init_eval_status = "unevaluated"
                elif resp.attempt_count == 1 and resp.final_source == "llm_initial":
                    init_eval_status = fin_eval_status
                else:
                    init_ver_st = (resp.initial_verification or {}).get("status")
                    init_eval_status = "incorrect" if init_ver_st == "INVALID" else fin_eval_status

                row = {
                    "item_id": it["id"],
                    "category": it["category"],
                    "policy_name": policy_name,
                    "status": resp.status,
                    "initial_selected_model": resp.initial_selected_model or resp.selected_model,
                    "final_selected_model": resp.selected_model,
                    "final_source": resp.final_source,
                    "attempt_count": resp.attempt_count,
                    "attempts": resp.attempts,
                    "recovery_action": resp.recovery_action,
                    "recovery_reason": resp.recovery_reason,
                    "initial_verification": resp.initial_verification,
                    "final_verification": resp.final_verification,
                    "initial_eval_status": init_eval_status,
                    "final_eval_status": fin_eval_status,
                    "response_cache_status": resp.response_cache_status,
                    "cache_rejection_reasons": resp.cache_rejection_reasons,
                    "total_model_switches": resp.total_model_switches,
                    "total_generated_tokens_all_attempts": resp.total_generated_tokens_all_attempts,
                    "budget_exhaustion_reason": resp.budget_exhaustion_reason,
                    "total_user_latency_ms": resp.timing.total_user_latency_ms,
                    "verification_duration_ms": resp.timing.verification_duration_ms,
                    "recovery_duration_ms": resp.timing.recovery_duration_ms,
                    "response_cache_lookup_ms": resp.timing.response_cache_lookup_ms,
                    "model_switch_ms": resp.timing.model_switch_ms,
                    "sampled_peak_process_tree_private_mb": resp.actual_resources.sampled_peak_process_tree_private_mb,
                }
                with rec_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                existing_records.append(row)
                done_keys.add(_pair_key(policy_name, it["id"]))

        by_pol: dict[str, list[dict[str, Any]]] = {}
        for r in existing_records:
            by_pol.setdefault(r["policy_name"], []).append(r)

        summaries = [
            aggregate_adaptive_policy_metrics(p, by_pol.get(p, []))
            for p in ordered_policies
        ]
        base_15 = next((s for s in summaries if s["policy"] == "always_1.5b"), None)
        for s in summaries:
            if base_15 and s["policy"] != "always_1.5b":
                s["paired_vs_always_1.5b"] = paired_mcnemar_comparison(
                    s["per_query_final"], base_15["per_query_final"]
                )

        cache_stage_res = run_live_cache_stage(orch) if run_cache_stage else None
        cleaned = [{k: v for k, v in s.items() if k != "per_query_final"} for s in summaries]
        plots = generate_adaptive_plots(
            output_dir=out_dir,
            summaries=cleaned,
            all_records=existing_records,
            cache_stage=cache_stage_res,
        )

        final_summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_items": len(items),
            "execution_order": ordered_policies,
            "warm_embedding_cache": warm_embedding_cache,
            "policy_summaries": cleaned,
            "cache_validation_stage": cache_stage_res,
            "online_registry": orch.performance_registry.snapshot(),
            "plots": plots,
        }
        (out_dir / "summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

        md = [
            "# RouteMind Phase 5 Adaptive Verification, Caching & Fallback Benchmark Summary",
            "",
            f"- **Items per policy**: {len(items)}",
            f"- **Warm embedding cache before policy timing**: `{warm_embedding_cache}`",
            f"- **Randomized Policy Order**: `{ordered_policies}`",
            "",
            "| Policy | Init Acc | Final E2E Acc (95% CI) | Pure-LLM E2E | Cov | Recovered/Dmg | Mean Lat | P95 Lat | Mean Verif | Mean Priv RAM | Switches | Sources |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for s in cleaned:
            ia = f"{(s['initial_accuracy'] or 0)*100:.1f}%" if s["initial_accuracy"] is not None else "N/A"
            fa = f"{(s['final_e2e_accuracy'] or 0)*100:.1f}%" if s["final_e2e_accuracy"] is not None else "N/A"
            pl = f"{(s['pure_llm_e2e_accuracy'] or 0)*100:.1f}%" if s["pure_llm_e2e_accuracy"] is not None else "N/A"
            ci = s["final_e2e_ci95"]
            ci_s = f"[{ci[0]*100:.1f}, {ci[1]*100:.1f}]" if ci[0] is not None else ""
            tl = f"{s['mean_total_latency_ms']:.1f} ms" if s["mean_total_latency_ms"] is not None else "N/A"
            p95 = f"{s['p95_total_latency_ms']:.1f} ms" if s["p95_total_latency_ms"] is not None else "N/A"
            vm = f"{s['mean_verification_ms']:.2f} ms" if s["mean_verification_ms"] is not None else "N/A"
            pm = f"{s['mean_private_ram_mb']:.1f} MB" if s["mean_private_ram_mb"] is not None else "N/A"
            md.append(
                f"| `{s['policy']}` | {ia} | {fa} {ci_s} | {pl} | {s['answer_coverage']*100:.0f}% | "
                f"+{s['recovered_incorrect_count']}/-{s['damaged_correct_count']} | {tl} | {p95} | {vm} | {pm} | "
                f"{s['total_switches']} | `{s['source_counts']}` |"
            )
        (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        return final_summary
    finally:
        orch.shutdown(unload_models=False)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.adaptive_runner")
    parser.add_argument("--stage", choices=["smoke", "dev_pilot", "cache", "frozen_eval"], default="smoke")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=5505)
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-cache-stage", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    manifest = build_phase5_corpus(seed=args.seed)
    logger.info("Phase 5 corpus manifest: %s", manifest)

    if args.stage == "cache":
        out_dir = args.output_dir or Path("results/adaptive_cache_v5")
        orch = InferenceOrchestrator(
            router_dir=Path("models/router/v1"),
            exact_cache_path=out_dir / "exact_cache.sqlite",
            semantic_cache_path=out_dir / "semantic_cache.sqlite",
        )
        try:
            res = run_live_cache_stage(orch)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "cache_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(json.dumps(res, indent=2))
        finally:
            orch.shutdown(unload_models=False)
        return 0

    if args.stage == "frozen_eval":
        all_eval = load_phase5_items(Path("datasets/benchmarks/adaptive_v5_eval.jsonl"))
        # Stratified selection across categories so every benchmark slice stays balanced
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for row in all_eval:
            by_cat.setdefault(row["category"], []).append(row)
        stratified: list[dict[str, Any]] = []
        idx = 0
        while len(stratified) < (args.limit if args.limit > 0 else len(all_eval)):
            added = False
            for cat in sorted(by_cat.keys()):
                if idx < len(by_cat[cat]):
                    stratified.append(by_cat[cat][idx])
                    added = True
                    if args.limit > 0 and len(stratified) >= args.limit:
                        break
            if not added:
                break
            idx += 1
        items = stratified
        out_dir = args.output_dir or Path("results/adaptive_eval_v5")
        policies = args.policies or DEFAULT_STAGE4_POLICIES
    elif args.stage == "dev_pilot":
        items = load_phase5_items(Path("datasets/benchmarks/adaptive_v5_dev.jsonl"))
        if args.limit > 0:
            items = items[: args.limit]
        out_dir = args.output_dir or Path("results/adaptive_dev_pilot_v5")
        policies = args.policies or ["always_0.5b", "always_1.5b", "small_first_verified", "small_first_fallback", "adaptive"]
    else:
        dev_items = load_phase5_items(Path("datasets/benchmarks/adaptive_v5_dev.jsonl"))
        # Pick representative balanced categories for quick smoke (~10 items)
        by_c: dict[str, dict[str, Any]] = {}
        for d in dev_items:
            by_c.setdefault(d["category"], d)
        items = list(by_c.values())[: args.limit]
        out_dir = args.output_dir or Path("results/adaptive_smoke_v5")
        policies = args.policies or ["always_0.5b", "always_1.5b", "small_first_fallback", "adaptive"]

    summary = run_adaptive_benchmark(
        items=items,
        policies=policies,
        output_dir=out_dir,
        seed=args.seed,
        resume=not args.no_resume,
        run_cache_stage=not args.no_cache_stage,
    )
    print(json.dumps({"output_dir": str(out_dir), "n_items": summary["n_items"], "policies": [s["policy"] for s in summary["policy_summaries"]]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
