"""RouteMind Phase 4 Command-Line Application (`python -m backend.cli`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from backend.orchestration.orchestrator import InferenceOrchestrator
from benchmarks.live_runner import DEFAULT_LIVE_POLICIES, run_live_benchmark
from benchmarks.live_workloads import build_live_eval_workload


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


def cmd_status(orch: InferenceOrchestrator, as_json: bool) -> int:
    hw = orch.hardware_manager.get_state(force_refresh=True)
    sched = orch.scheduler.stats()
    cache_stats = (
        orch.predictor.embedding_provider._cache.stats()
        if orch.predictor is not None and orch.predictor.embedding_provider._cache is not None
        else None
    )
    payload = {
        "hardware": hw.model_dump(exclude={"raw_snapshot"}),
        "scheduler": sched,
        "embedding_cache": cache_stats,
        "artifact_integrity": orch.artifact_integrity,
    }
    if as_json:
        _print_json(payload)
        return 0
    print("=== RouteMind System Status ===")
    print(f"RAM        : {hw.ram_available_mb:.1f} MB free / {hw.ram_total_mb:.1f} MB total ({hw.ram_percent:.1f}% used)")
    print(f"CPU        : {hw.cpu_percent}% ({hw.cpu_physical_cores} physical / {hw.cpu_logical_cores} logical cores)")
    print(f"GPU        : {hw.gpu_acceleration_info}")
    print(f"Loaded LLMs: {hw.resident_models or 'None'}")
    print(f"Guard      : {hw.resource_guard_status} (allowed={hw.resource_guard_allowed})")
    print(f"Scheduler  : active={sched['active_requests']}/{sched['max_concurrent']}, queue={sched['queue_depth']}/{sched['max_queue_size']}")
    if cache_stats:
        print(f"Emb Cache  : mem={cache_stats['memory_entries']}/{cache_stats['memory_max_entries']}, sqlite={cache_stats['sqlite_entries']}, hit_rate={cache_stats['hit_rate']}")
    return 0


def cmd_models(orch: InferenceOrchestrator, as_json: bool) -> int:
    entries = orch.registry.refresh(orch.engine, force=True)
    op_stats = orch.performance_registry.snapshot()
    if as_json:
        _print_json(
            {
                "candidates": {k: v.model_dump() for k, v in entries.items()},
                "operational_registry": op_stats,
            }
        )
        return 0
    print("=== Live Candidate Model Registry ===")
    for mid, e in sorted(entries.items()):
        print(
            f"- {mid:15s} avail={str(e.available):5s} loaded={str(e.loaded):5s} "
            f"digest={e.digest_status:21s} health={e.health:11s} "
            f"size={f'{e.file_size_mb:.1f}MB' if e.file_size_mb else 'N/A':>8s} "
            f"excluded={e.excluded_by_policy}"
        )
        stats = (op_stats.get("models") or {}).get(mid)
        if stats:
            print(
                f"    ops: n={stats['total_requests']} succ={stats['operational_success_rate']} "
                f"mean_lat={stats['mean_observed_latency_ms']}ms loads={stats['model_load_count']}"
            )
    return 0


def cmd_explain(orch: InferenceOrchestrator, args: argparse.Namespace) -> int:
    outcome = orch.explain(
        query=args.query,
        policy=args.policy,
        max_output_tokens=args.max_tokens,
        num_ctx=args.num_ctx,
        timeout_seconds=args.timeout,
    )
    if args.json:
        _print_json(outcome.model_dump())
        return 0
    print("=== RouteMind Routing Explanation (Estimates Only — Not Verified Correctness) ===")
    print(f"Policy   : {outcome.policy_name} (backend={outcome.routing_backend})")
    print(f"Selected : {outcome.selected_model or 'ABSTAINED'} | Reason: {outcome.selection_reason}")
    if outcome.excluded_candidates:
        print(f"Excluded : {outcome.excluded_candidates}")
    for ev in outcome.candidate_evaluations:
        print(f"  - {ev}")
    return 0


def cmd_generate(orch: InferenceOrchestrator, args: argparse.Namespace) -> int:
    def _on_chunk(ch: object) -> None:
        txt = getattr(ch, "delta_text", "")
        if txt:
            print(txt, end="", flush=True)

    resp = orch.generate(
        query=args.query,
        policy=args.policy,
        timeout_seconds=args.timeout,
        max_output_tokens=args.max_tokens,
        num_ctx=args.num_ctx,
        temperature=args.temperature,
        stream=args.stream,
        verification_mode=args.verify_mode,
        recovery_profile=args.profile,
        max_attempts=args.max_attempts,
        max_model_transitions=args.max_transitions,
        use_exact_response_cache=(True if args.cache else (False if args.no_cache else None)),
        use_semantic_response_cache=True if args.semantic_cache else None,
        persist_response_cache=True if args.persist_cache else None,
        source_text=args.source,
        on_chunk=_on_chunk if (args.stream and not args.json) else None,
    )
    if args.stream and not args.json:
        print()
    if args.json:
        _print_json(resp.model_dump())
        return 0 if resp.status == "completed" else 1

    print(
        f"\n[{resp.status}] model={resp.selected_model} initial={resp.initial_selected_model or resp.selected_model} "
        f"source={resp.final_source} policy={resp.policy_name} backend={resp.routing_backend}"
    )
    if not args.stream and resp.text:
        print(resp.text)
    if resp.error_message:
        print(f"Error: {resp.error_message}")
    if resp.abstention_reason:
        print(f"Abstained: {resp.abstention_reason} ({resp.selection_reason})")
    if resp.final_verification:
        fv = resp.final_verification
        print(
            f"Verification: status={fv.get('status')} scope={fv.get('scope')} "
            f"format_valid={fv.get('format_valid')} semantic_verified={fv.get('semantic_verified')} "
            f"action={resp.recovery_action} attempts={resp.attempt_count}"
        )
    if args.trace and resp.attempts:
        print("Execution Trace:")
        for att in resp.attempts:
            print(
                f"  - attempt #{att['attempt_index']} model={att['model_id']} "
                f"action={att['action_type']} status={att.get('verification_status')} "
                f"lat={att['latency_ms']:.1f}ms failures={att.get('failure_categories')}"
            )
    print(
        f"Latency: total={resp.timing.total_user_latency_ms:.1f}ms | "
        f"routing={resp.timing.routing_overhead_ms or 0.0:.1f}ms | "
        f"switch={resp.timing.model_switch_ms or 0.0:.1f}ms | "
        f"inference={resp.timing.inference_runtime_ms or 0.0:.1f}ms | "
        f"verif={resp.timing.verification_duration_ms or 0.0:.1f}ms | "
        f"tokens={resp.total_generated_tokens_all_attempts or resp.actual_generated_tokens} ({resp.tokens_per_second or 0.0:.1f} tok/s)"
    )
    print(
        f"Resources: avail_before={resp.actual_resources.pre_inference_available_ram_mb:.1f}MB | "
        f"peak_priv={resp.actual_resources.sampled_peak_process_tree_private_mb}MB | "
        f"emb_cache={resp.embedding_cache_status} | resp_cache={resp.response_cache_status}"
    )
    return 0 if resp.status == "completed" else 1


def cmd_cache(orch: InferenceOrchestrator, args: argparse.Namespace) -> int:
    if args.cache_action == "status":
        st = orch.cache_status()
        if args.json:
            _print_json(st)
        else:
            print("=== RouteMind Cache Status ===")
            for k, v in st.items():
                print(f"- {k}: {v}")
        return 0
    if args.cache_action == "clear":
        cleared = orch.cache_clear(include_embeddings=args.include_embeddings)
        if args.json:
            _print_json(cleared)
        else:
            print(f"Cleared caches: {cleared}")
        return 0
    return 1


def cmd_verify(orch: InferenceOrchestrator, args: argparse.Namespace) -> int:
    res = orch.verify_response(
        query=args.query,
        response_text=args.response,
        source_text=args.source,
        mode=args.mode,
    )
    if args.json:
        _print_json(res.model_dump())
    else:
        print("=== RouteMind Standalone Verification Result ===")
        print(
            f"Status={res.status} | Method={res.method} | Scope={res.scope} | "
            f"format_valid={res.format_valid} | semantic_verified={res.semantic_verified}"
        )
        print(f"Evidence: {res.evidence}")
        if res.failure_categories:
            print(f"Failures: {res.failure_categories}")
        if res.deterministic_answer is not None:
            print(f"Deterministic Solver Value: {res.deterministic_answer} (separate from LLM response)")
    return 0 if res.status != "INVALID" else 1


def cmd_chat(orch: InferenceOrchestrator, args: argparse.Namespace) -> int:
    print(f"RouteMind Interactive Local Chat (policy={args.policy}). Type '/exit' to quit.")
    while True:
        try:
            prompt = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break
        if not prompt:
            continue
        if prompt.lower() in ("/exit", "/quit", "exit", "quit"):
            break

        req_id = f"chat_{hash(prompt) & 0xFFFF:04x}"
        print("assistant> ", end="", flush=True)
        try:
            resp = orch.generate(
                request_id=req_id,
                query=prompt,
                policy=args.policy,
                timeout_seconds=args.timeout,
                max_output_tokens=args.max_tokens,
                num_ctx=args.num_ctx,
                stream=True,
                on_chunk=lambda c: print(c.delta_text, end="", flush=True),
            )
            print(
                f"\n[model={resp.selected_model} | status={resp.status} | "
                f"total={resp.timing.total_user_latency_ms:.0f}ms | "
                f"priv_ram={resp.actual_resources.sampled_peak_process_tree_private_mb}MB]"
            )
            if resp.status != "completed" and (resp.error_message or resp.abstention_reason):
                print(f"[note] {resp.error_message or resp.abstention_reason}")
        except KeyboardInterrupt:
            orch.cancel(req_id)
            print("\n[cancelled]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m backend.cli", description="RouteMind Live Inference CLI")
    parser.add_argument("--router-dir", type=Path, default=Path("models/router/v1"))
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Inspect local hardware, ResourceGuard, queue, and cache state.")
    sub.add_parser("models", help="Inspect live Ollama candidate registry, digests, and runtime stats.")

    p_exp = sub.add_parser("explain", help="Explain routing predictions & feasibility without generating.")
    p_exp.add_argument("--query", required=True)
    p_exp.add_argument("--policy", default="balanced")
    p_exp.add_argument("--max-tokens", type=int, default=128)
    p_exp.add_argument("--num-ctx", type=int, default=1024)
    p_exp.add_argument("--timeout", type=float, default=60.0)

    p_gen = sub.add_parser("generate", help="Run single query through live InferenceOrchestrator.")
    p_gen.add_argument("--query", required=True)
    p_gen.add_argument("--policy", default="balanced")
    p_gen.add_argument("--max-tokens", type=int, default=128)
    p_gen.add_argument("--num-ctx", type=int, default=1024)
    p_gen.add_argument("--temperature", type=float, default=0.0)
    p_gen.add_argument("--timeout", type=float, default=60.0)
    p_gen.add_argument("--stream", action="store_true")
    p_gen.add_argument("--verify-mode", choices=["none", "advisory", "verified", "strict"], default="none")
    p_gen.add_argument("--profile", choices=["fast", "balanced", "reliable", "memory_constrained"], default="balanced")
    p_gen.add_argument("--max-attempts", type=int, default=2)
    p_gen.add_argument("--max-transitions", type=int, default=1)
    p_gen.add_argument("--cache", action="store_true", help="Enable exact response caching.")
    p_gen.add_argument("--no-cache", action="store_true", help="Explicitly bypass exact response caching.")
    p_gen.add_argument("--semantic-cache", action="store_true", help="Enable conservative validated semantic cache.")
    p_gen.add_argument("--persist-cache", action="store_true", help="Opt-in to persisting response cache content on disk.")
    p_gen.add_argument("--source", default=None, help="Optional supplied source context for extraction verification.")
    p_gen.add_argument("--trace", action="store_true", help="Print attempt-level execution trace.")

    p_cache = sub.add_parser("cache", help="Inspect or clear response and embedding caches.")
    p_cache.add_argument("cache_action", choices=["status", "clear"])
    p_cache.add_argument("--include-embeddings", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify a response standalone without calling an LLM.")
    p_ver.add_argument("--query", required=True)
    p_ver.add_argument("--response", required=True)
    p_ver.add_argument("--source", default=None)
    p_ver.add_argument("--mode", choices=["advisory", "verified", "strict"], default="verified")

    p_chat = sub.add_parser("chat", help="Interactive local streaming chat session.")
    p_chat.add_argument("--policy", default="balanced")
    p_chat.add_argument("--max-tokens", type=int, default=128)
    p_chat.add_argument("--num-ctx", type=int, default=1024)
    p_chat.add_argument("--timeout", type=float, default=60.0)

    p_bm = sub.add_parser("benchmark", help="Run a bounded live orchestration benchmark.")
    p_bm.add_argument("--policy", nargs="+", default=["latency_first"])
    p_bm.add_argument("--limit", type=int, default=10)
    p_bm.add_argument("--seed", type=int, default=7777)
    p_bm.add_argument("--output-dir", type=Path, default=Path("results/live_cli_benchmark"))
    p_bm.add_argument("--run-workloads", action="store_true")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        items, _ = build_live_eval_workload(n_queries=args.limit, seed=args.seed)
        res = run_live_benchmark(
            policies=args.policy,
            items=items,
            output_dir=args.output_dir,
            seed=args.seed,
            run_workload_suite=args.run_workloads,
        )
        _print_json({"output_dir": str(args.output_dir), "policy_summaries": res["policy_summaries"]})
        return 0

    orch = InferenceOrchestrator(router_dir=args.router_dir)
    try:
        if args.command == "status":
            return cmd_status(orch, args.json)
        if args.command == "models":
            return cmd_models(orch, args.json)
        if args.command == "explain":
            return cmd_explain(orch, args)
        if args.command == "generate":
            return cmd_generate(orch, args)
        if args.command == "chat":
            return cmd_chat(orch, args)
        if args.command == "cache":
            return cmd_cache(orch, args)
        if args.command == "verify":
            return cmd_verify(orch, args)
    finally:
        orch.shutdown(unload_models=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
