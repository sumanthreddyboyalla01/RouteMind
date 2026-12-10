"""Resumable live orchestration benchmark runner for Phase 4 policy comparisons & workloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from backend.evaluation.dataset import BenchmarkItem, load_any_benchmark_items
from backend.evaluation.evaluator import evaluate_response
from backend.orchestration.orchestrator import InferenceOrchestrator
from benchmarks.live_reporting import aggregate_live_policy_metrics, generate_live_plots
from benchmarks.live_workloads import build_live_eval_workload
from training.evaluate import paired_mcnemar_comparison

logger = logging.getLogger(__name__)

DEFAULT_LIVE_POLICIES: list[str] = [
    "always_0.5b",
    "always_1.5b",
    "query_length_heuristic",
    "resource_aware_heuristic",
    "balanced",
    "latency_first",
    "memory_first",
    "switching_aware",
]


def _unload_all_lightweight(orch: InferenceOrchestrator) -> None:
    for m in ("qwen2.5:0.5b", "qwen2.5:1.5b"):
        try:
            orch.residency.safe_unload(m, reason="workload_reset")
        except Exception:
            pass


def _pair_key(policy: str, item_id: str) -> str:
    return f"{policy}|{item_id}"


def run_live_benchmark(
    policies: Sequence[str],
    items: Sequence[BenchmarkItem],
    output_dir: Path,
    timeout_seconds: float = 60.0,
    num_ctx: int = 1024,
    temperature: float = 0.0,
    stream: bool = True,
    seed: int = 42,
    unload_between_policies: bool = True,
    use_embedding_cache: bool = True,
    resume: bool = True,
    run_workload_suite: bool = False,
) -> dict[str, Any]:
    """Execute matched live orchestration benchmark across policies with incremental checkpointing."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "live_records.jsonl"
    ckpt_path = out_dir / "checkpoint.json"
    cfg_path = out_dir / "config.json"

    norm_policies = [p.strip().lower().replace("-", "_") for p in policies]
    cfg_payload = {
        "policies": norm_policies,
        "item_ids": [it.id for it in items],
        "num_ctx": num_ctx,
        "temperature": temperature,
        "stream": stream,
        "timeout_seconds": timeout_seconds,
        "seed": seed,
        "use_embedding_cache": use_embedding_cache,
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    done_keys: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    if resume and ckpt_path.exists() and cfg_path.exists():
        saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if saved_cfg.get("config_hash") != cfg_hash:
            raise ValueError(
                f"Incompatible resume configuration in {out_dir}: {saved_cfg.get('config_hash')} != {cfg_hash}"
            )
        if rec_path.exists():
            for line in rec_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    existing_records.append(obj)
                    done_keys.add(_pair_key(obj["policy_name"], obj["item_id"]))
    else:
        cfg_path.write_text(
            json.dumps({"config_hash": cfg_hash, **cfg_payload, "created_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2),
            encoding="utf-8",
        )
        if rec_path.exists():
            rec_path.unlink()

    # Counterbalance policy execution order deterministically
    rng = random.Random(seed)
    ordered_policies = list(norm_policies)
    rng.shuffle(ordered_policies)

    orch = InferenceOrchestrator(
        router_dir=Path("models/router/v1"),
        embedding_cache_path=Path("data/embedding_cache.sqlite"),
        telemetry_path=out_dir / "orchestrator_telemetry.jsonl",
        performance_registry_path=out_dir / "online_perf_registry.json",
        log_content=False,
    )

    try:
        # Warm MiniLM embedding cache only if use_embedding_cache=True before timing policies fairly?
        # Keep cold/cache realistic per first encounter unless explicitly reset!
        for policy_name in ordered_policies:
            if unload_between_policies:
                _unload_all_lightweight(orch)
                orch.hardware_manager.invalidate_cache()

            pending = [it for it in items if _pair_key(policy_name, it.id) not in done_keys]
            logger.info("Live policy=%s pending=%d/%d", policy_name, len(pending), len(items))
            for it in pending:
                resp = orch.generate(
                    query=it.prompt,
                    policy=policy_name,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=it.max_tokens,
                    num_ctx=num_ctx,
                    temperature=temperature,
                    stream=stream,
                    use_embedding_cache=use_embedding_cache,
                )

                if resp.status == "completed":
                    ev = evaluate_response(it, resp.text)
                    eval_status = ev.status
                    eval_reason = ev.reason
                elif resp.status == "abstained":
                    eval_status = "not_run"
                    eval_reason = resp.abstention_reason
                else:
                    eval_status = "not_run"
                    eval_reason = resp.error_message or resp.status

                row = {
                    "item_id": it.id,
                    "category": it.category,
                    "policy_name": policy_name,
                    "status": resp.status,
                    "selected_model": resp.selected_model,
                    "routing_backend": resp.routing_backend,
                    "degraded_reason": resp.degraded_reason,
                    "abstention_reason": resp.abstention_reason,
                    "predicted_correctness_probability": resp.predicted_correctness_probability,
                    "predicted_latency_ms": resp.predicted_latency_ms,
                    "predicted_memory_mb": resp.predicted_memory_mb,
                    "evaluation_status": eval_status,
                    "evaluation_reason": eval_reason,
                    "model_switched": resp.model_switched,
                    "is_cold_start": resp.is_cold_start,
                    "embedding_cache_status": resp.embedding_cache_status,
                    "feature_extraction_ms": resp.timing.feature_extraction_ms,
                    "routing_decision_ms": resp.timing.routing_decision_ms,
                    "routing_overhead_ms": resp.timing.routing_overhead_ms,
                    "queue_wait_ms": resp.timing.queue_wait_ms,
                    "model_switch_ms": resp.timing.model_switch_ms,
                    "model_load_ms": resp.timing.model_load_ms,
                    "time_to_first_token_ms": resp.timing.time_to_first_token_ms,
                    "inference_runtime_ms": resp.timing.inference_runtime_ms,
                    "total_user_latency_ms": resp.timing.total_user_latency_ms,
                    "tokens_per_second": resp.tokens_per_second,
                    "sampled_peak_system_ram_mb": resp.actual_resources.sampled_peak_system_ram_mb,
                    "sampled_peak_process_tree_private_mb": resp.actual_resources.sampled_peak_process_tree_private_mb,
                    "embedding_memory_delta_mb": resp.actual_resources.embedding_memory_delta_mb,
                }
                existing_records.append(row)
                done_keys.add(_pair_key(policy_name, it.id))
                with rec_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                tmp_ck = ckpt_path.with_suffix(".json.tmp")
                tmp_ck.write_text(
                    json.dumps(
                        {
                            "config_hash": cfg_hash,
                            "completed_count": len(done_keys),
                            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                os.replace(tmp_ck, ckpt_path)

        # Optional specialized workload measurements (Cold vs Warm, Cache Hit vs Miss, Concurrency)
        workload_summaries: dict[str, Any] = {}
        if run_workload_suite and len(items) >= 3:
            sample_item = items[0]
            # Workload A vs B: Cold start vs Warm repeat (3 prompts)
            _unload_all_lightweight(orch)
            cold_r = orch.generate(
                query=sample_item.prompt,
                policy="switching_aware",
                timeout_seconds=timeout_seconds,
                max_output_tokens=sample_item.max_tokens,
                num_ctx=num_ctx,
                stream=True,
                use_embedding_cache=False,
            )
            warm_lats = []
            for _ in range(3):
                wr = orch.generate(
                    query=sample_item.prompt,
                    policy="switching_aware",
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=sample_item.max_tokens,
                    num_ctx=num_ctx,
                    stream=True,
                    use_embedding_cache=True,
                )
                if wr.status == "completed":
                    warm_lats.append(wr.timing.total_user_latency_ms)
            workload_summaries["cold_vs_warm"] = {
                "cold_start_total_ms": cold_r.timing.total_user_latency_ms,
                "warm_repeat_mean_ms": (sum(warm_lats) / len(warm_lats)) if warm_lats else None,
            }

            # Workload D: Repeated-query uncached vs memory-cached embedding routing overhead
            miss_r = orch.generate(
                query=items[1].prompt,
                policy="balanced",
                timeout_seconds=timeout_seconds,
                max_output_tokens=items[1].max_tokens,
                num_ctx=num_ctx,
                stream=False,
                use_embedding_cache=False,
            )
            hit_r = orch.generate(
                query=items[1].prompt,
                policy="balanced",
                timeout_seconds=timeout_seconds,
                max_output_tokens=items[1].max_tokens,
                num_ctx=num_ctx,
                stream=False,
                use_embedding_cache=True,
            )
            workload_summaries["cache_hit_vs_miss"] = {
                "uncached_routing_ms": miss_r.timing.routing_overhead_ms,
                "cached_routing_ms": hit_r.timing.routing_overhead_ms,
            }

            # Workload E: Safe 3-way concurrent requests measuring bounded FIFO queueing
            conc_prompts = [items[i % len(items)] for i in range(3)]
            with ThreadPoolExecutor(max_workers=3) as pool:
                futs = [
                    pool.submit(
                        orch.generate,
                        query=it_c.prompt,
                        policy="latency_first",
                        timeout_seconds=timeout_seconds,
                        max_output_tokens=it_c.max_tokens,
                        num_ctx=num_ctx,
                        stream=False,
                        priority=idx,
                    )
                    for idx, it_c in enumerate(conc_prompts)
                ]
                conc_resps = [f.result() for f in futs]
            workload_summaries["concurrent_queue_delays_ms"] = [
                round(r.timing.queue_wait_ms or 0.0, 2) for r in conc_resps
            ]
            workload_summaries["concurrent_statuses"] = [r.status for r in conc_resps]

        # Summarize across policies
        by_policy: dict[str, list[dict[str, Any]]] = {p: [] for p in norm_policies}
        for r in existing_records:
            by_policy.setdefault(r["policy_name"], []).append(r)

        policy_summaries = [
            aggregate_live_policy_metrics(p, by_policy.get(p, [])) for p in norm_policies
        ]
        base_15 = next((s for s in policy_summaries if s["policy"] == "always_1.5b"), None)
        for s in policy_summaries:
            if base_15 and s["policy"] != "always_1.5b":
                s["paired_vs_always_1.5b"] = paired_mcnemar_comparison(
                    s["per_query_outcomes"], base_15["per_query_outcomes"]
                )
        cleaned_summaries = [
            {k: v for k, v in s.items() if k != "per_query_outcomes"} for s in policy_summaries
        ]

        plot_paths = generate_live_plots(
            output_dir=out_dir,
            policy_summaries=cleaned_summaries,
            all_records=existing_records,
            workload_summaries=workload_summaries or None,
        )

        final_summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "workload_items": len(items),
            "execution_order": ordered_policies,
            "policy_summaries": cleaned_summaries,
            "workload_suite": workload_summaries,
            "online_registry": orch.performance_registry.snapshot(),
            "plots": plot_paths,
        }
        (out_dir / "summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")

        # Markdown summary
        md_lines = [
            "# RouteMind Phase 4 Live Orchestration Benchmark Summary",
            "",
            f"- **Items per policy**: {len(items)}",
            f"- **Randomized Policy Order**: `{ordered_policies}`",
            "",
            "| Policy | E2E Acc (95% CI) | Answered Acc | Cov | Mean Total Lat | P95 Total Lat | Mean Inference | Mean Switch | Mean Priv RAM | Switches | Selections |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for s in cleaned_summaries:
            acc = f"{(s['end_to_end_accuracy'] or 0)*100:.1f}%" if s["end_to_end_accuracy"] is not None else "N/A"
            ans = f"{(s['answered_accuracy'] or 0)*100:.1f}%" if s["answered_accuracy"] is not None else "N/A"
            ci = s["end_to_end_accuracy_ci95"]
            ci_s = f"[{ci[0]*100:.1f}, {ci[1]*100:.1f}]" if ci[0] is not None else ""
            tl = f"{s['mean_total_latency_ms']:.1f} ms" if s["mean_total_latency_ms"] is not None else "N/A"
            p95 = f"{s['p95_total_latency_ms']:.1f} ms" if s["p95_total_latency_ms"] is not None else "N/A"
            il = f"{s['mean_inference_latency_ms']:.1f} ms" if s["mean_inference_latency_ms"] is not None else "N/A"
            sw = f"{s['mean_model_switch_ms']:.1f} ms" if s["mean_model_switch_ms"] is not None else "0.0 ms"
            pm = f"{s['mean_private_ram_mb']:.1f} MB" if s["mean_private_ram_mb"] is not None else "N/A"
            md_lines.append(
                f"| `{s['policy']}` | {acc} {ci_s} | {ans} | {s['answer_coverage']*100:.0f}% | {tl} | {p95} | {il} | {sw} | {pm} | {s['model_switch_count']} | `{s['model_selections']}` |"
            )
        if workload_summaries:
            md_lines.extend(["", "## Specialized Workloads", "```json", json.dumps(workload_summaries, indent=2), "```"])
        (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return final_summary
    finally:
        orch.shutdown(unload_models=False)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.live_runner")
    parser.add_argument("--policies", nargs="+", default=DEFAULT_LIVE_POLICIES)
    parser.add_argument("--dataset", type=Path, default=None, help="Existing JSONL benchmark or leave empty to generate live_eval_v4.")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7777)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--num-ctx", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, default=Path("results/live_benchmark_v4"))
    parser.add_argument("--no-unload-between", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--run-workloads", action="store_true", help="Include Cold vs Warm, Cache Hit vs Miss, and Concurrent workloads.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    if args.dataset is not None and args.dataset.exists():
        items = load_any_benchmark_items(args.dataset)[: args.limit]
    else:
        items, manifest = build_live_eval_workload(n_queries=args.limit, seed=args.seed)
        logger.info("Built independent live workload: %s", manifest)

    res = run_live_benchmark(
        policies=args.policies,
        items=items,
        output_dir=args.output_dir,
        timeout_seconds=args.timeout,
        num_ctx=args.num_ctx,
        temperature=args.temperature,
        seed=args.seed,
        unload_between_policies=not args.no_unload_between,
        use_embedding_cache=not args.no_cache,
        resume=not args.no_resume,
        run_workload_suite=args.run_workloads,
    )
    print(json.dumps({"output_dir": str(args.output_dir), "policies": len(res["policy_summaries"]), "items": res["workload_items"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
