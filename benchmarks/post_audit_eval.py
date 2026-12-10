"""Versioned post-audit live evaluation harness (`routemind_post_audit_v1`).

Preserves all Phase 1-8 historical results untouched while evaluating the remediated
RouteMind v1.0.1 system on an independent, template-deduplicated workload recording raw
initial and final attempt texts with independent reference grading.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from backend.caching.exact_cache import VERIFICATION_VERSION
from backend.datasets.quality import char_shingles, jaccard_similarity, normalize_prompt_text
from backend.evaluation.dataset import BenchmarkItem
from backend.evaluation.evaluator import EVALUATOR_VERSION, evaluate_response
from backend.orchestration.orchestrator import InferenceOrchestrator
from benchmarks.phase7_stats import (
    holm_bonferroni_adjust,
    paired_accuracy_non_inferiority,
    paired_bootstrap_diff_ci,
    wilson_ci,
)
from training.evaluate import paired_mcnemar_comparison

POST_AUDIT_CORPUS_VERSION = "routemind_post_audit_v3"

POST_AUDIT_POLICIES: list[str] = [
    "always_0.5b",
    "always_1.5b",
    "query_length_heuristic",
    "small_first_same_retry",
    "switching_aware_v2",
    "neural_residency_fallback",
]

_PRIOR_FILES = (
    Path("datasets/benchmarks/dev_v1.jsonl"),
    Path("datasets/processed/train.jsonl"),
    Path("datasets/processed/validation.jsonl"),
    Path("datasets/processed/test.jsonl"),
    Path("datasets/benchmarks/live_eval_v4.jsonl"),
    Path("datasets/benchmarks/adaptive_v5_corpus.jsonl"),
    Path("datasets/benchmarks/routemind_final_v7_corpus.jsonl"),
)


def _load_prior_norms() -> tuple[set[str], list[frozenset[int]]]:
    norms: set[str] = set()
    shingles: list[frozenset[int]] = []
    for p in _PRIOR_FILES:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            n = normalize_prompt_text(str(obj.get("prompt", "")))
            if n:
                norms.add(n)
                shingles.append(char_shingles(n, 6))
    return norms, shingles


def build_post_audit_corpus(seed: int = 8101) -> list[dict[str, Any]]:
    """Generate 30 distinct, zero-overlap post-audit evaluation items across unique templates."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    # 1. 6 distinct arithmetic items (unique templates & numbers)
    arith_specs = [
        ("Calculate (37 * 14) + 19. Output only the integer.", 37 * 14 + 19, "pa_arith_mul_add"),
        ("What is 29 plus 13 multiplied by 4? Output only the number.", 29 + 13 * 4, "pa_arith_prec_add_mul"),
        ("Evaluate (64 + 18) * 7 minus 11. Reply with digits only.", (64 + 18) * 7 - 11, "pa_arith_paren_sub"),
        ("Compute 420 divided by 15 plus 28. Integer only.", 420 // 15 + 28, "pa_arith_div_add"),
        ("What integer equals 53 times 17 minus 101? Output only the number.", 53 * 17 - 101, "pa_arith_mul_sub"),
        ("Find (19 * 23) - (14 * 8). Output only the integer.", (19 * 23) - (14 * 8), "pa_arith_diff_prod"),
    ]
    for i, (prompt, ans, fam) in enumerate(arith_specs):
        items.append(
            {
                "id": f"pa_arith_{i:02d}",
                "category": "arithmetic",
                "prompt": prompt,
                "reference_answer": ans,
                "evaluation_method": "numeric",
                "verification_spec": {"tolerance": 1e-4},
                "evaluable_for_accuracy": True,
                "max_tokens": 48,
                "template_family_id": fam,
                "source": "synthetic_deterministic_post_audit_v1",
            }
        )

    # 2. 6 distinct source-field extraction items (testing field-role boundaries & negation traps)
    ext_specs = [
        ("Extract the invoice number.", "Order ID ORD-1102; invoice number INV-8421; tax year 2026.", "INV-8421", "pa_ext_role_sep"),
        ("Extract the ticket code.", "Old ticket TKT-10200 retired. Active ticket code is TKT-1020.", "TKT-1020", "pa_ext_boundary"),
        ("Extract the batch ID.", "Batch ID is not BCH-901; it is BCH-904 according to QA signoff.", "BCH-904", "pa_ext_neg_source"),
        ("Extract the parcel tracking number.", "Sender code SND-4410. Parcel tracking number TRK-6632 dispatched.", "TRK-6632", "pa_ext_tracking"),
        ("Extract the audit reference.", "Draft audit reference AUD-300 suppressed. Final audit reference AUD-318 issued.", "AUD-318", "pa_ext_audit_ref"),
        ("Extract the purchase order ID.", "Contract CON-712 active. Purchase order ID PO-5519 approved.", "PO-5519", "pa_ext_po"),
    ]
    for i, (prompt, src, ans, fam) in enumerate(ext_specs):
        items.append(
            {
                "id": f"pa_ext_{i:02d}",
                "category": "information_extraction",
                "prompt": f"{prompt} Output ONLY the exact code.",
                "reference_answer": ans,
                "evaluation_method": "normalized_exact_match",
                "verification_spec": {"source_text": src},
                "evaluable_for_accuracy": True,
                "max_tokens": 32,
                "template_family_id": fam,
                "source": "synthetic_deterministic_post_audit_v1",
            }
        )

    # 3. 6 distinct strict JSON schema items
    json_specs = [
        (
            'Return strict JSON only with keys "service" (string) and "port" (integer>=1) for service "cache" on port 6379.',
            {"service": "cache", "port": 6379},
            {"type": "object", "properties": {"service": {"type": "string"}, "port": {"type": "integer", "minimum": 1}}, "required": ["service", "port"], "additionalProperties": False},
            ["service", "port"],
            "pa_json_svc",
        ),
        (
            'Output valid JSON object with keys "env" ("prod") and "replicas" (integer>=2): env="prod", replicas=3.',
            {"env": "prod", "replicas": 3},
            {"type": "object", "properties": {"env": {"type": "string"}, "replicas": {"type": "integer", "minimum": 2}}, "required": ["env", "replicas"], "additionalProperties": False},
            ["env", "replicas"],
            "pa_json_deploy",
        ),
        (
            'Emit valid JSON only with keys "currency" ("INR") and "amount" (integer): currency="INR", amount=250.',
            {"currency": "INR", "amount": 250},
            {"type": "object", "properties": {"currency": {"type": "string"}, "amount": {"type": "integer", "minimum": 0}}, "required": ["currency", "amount"], "additionalProperties": False},
            ["currency", "amount"],
            "pa_json_bill",
        ),
        (
            'Output JSON only for health check: {"status":"ok","code":200}. Exact values required.',
            {"status": "ok", "code": 200},
            {"type": "object", "properties": {"status": {"type": "string"}, "code": {"type": "integer", "minimum": 100}}, "required": ["status", "code"], "additionalProperties": False},
            ["status", "code"],
            "pa_json_health",
        ),
        (
            'Return valid JSON object with keys "host" ("127.0.0.1") and "tls" (false boolean).',
            {"host": "127.0.0.1", "tls": False},
            {"type": "object", "properties": {"host": {"type": "string"}, "tls": {"type": "boolean"}}, "required": ["host", "tls"], "additionalProperties": False},
            ["host", "tls"],
            "pa_json_net",
        ),
        (
            'Return JSON object with nested "meta" object containing integer "version"=2 and top-level string "name"="router".',
            {"name": "router", "meta": {"version": 2}},
            {"type": "object", "properties": {"name": {"type": "string"}, "meta": {"type": "object", "properties": {"version": {"type": "integer"}}, "required": ["version"]}}, "required": ["name", "meta"]},
            ["name", "meta"],
            "pa_json_nested",
        ),
    ]
    for i, (prompt, ref, schema, rkeys, fam) in enumerate(json_specs):
        items.append(
            {
                "id": f"pa_json_{i:02d}",
                "category": "structured_json_generation",
                "prompt": prompt,
                "reference_answer": ref,
                "evaluation_method": "structured_json_fields",
                "verification_spec": {
                    "required_keys": rkeys,
                    "expected_values": ref,
                    "expected_json_schema": schema,
                },
                "evaluable_for_accuracy": True,
                "max_tokens": 64,
                "template_family_id": fam,
                "source": "synthetic_deterministic_post_audit_v1",
            }
        )

    # 4. 6 distinct unique-template classification / NLI items (zero repeated premises!)
    cls_specs = [
        ("Premise: The backup worker finished writing 400 rows before shutdown. Hypothesis: Zero rows reached backup storage. Classify strictly as entailment, contradiction, or neutral.", "contradiction", ["entailment", "contradiction", "neutral"], "pa_nli_backup"),
        ("Premise: The API bound strictly to loopback interface 127.0.0.1. Hypothesis: The server listens on a loopback address. Classify strictly as entailment, contradiction, or neutral.", "entailment", ["entailment", "contradiction", "neutral"], "pa_nli_loopback"),
        ("Premise: Latency telemetry rotated after hitting 16 MB. Hypothesis: A developer inspected the rotated file at noon. Classify strictly as entailment, contradiction, or neutral.", "neutral", ["entailment", "contradiction", "neutral"], "pa_nli_rotate"),
        ("Statement: 'We rejected the deployment immediately due to checksum failure.' Classify sentiment strictly as positive or negative.", "negative", ["positive", "negative"], "pa_cls_sent1"),
        ("Statement: 'All regression checks passed on clean checkout without warnings.' Classify sentiment strictly as positive or negative.", "positive", ["positive", "negative"], "pa_cls_sent2"),
        ("Premise: Semantic caching remains disabled unless toggled by settings. Hypothesis: Semantic caching starts enabled automatically. Classify strictly as entailment, contradiction, or neutral.", "contradiction", ["entailment", "contradiction", "neutral"], "pa_nli_semcache"),
    ]
    for i, (prompt, ans, lbls, fam) in enumerate(cls_specs):
        items.append(
            {
                "id": f"pa_cls_{i:02d}",
                "category": "text_classification",
                "prompt": prompt,
                "reference_answer": ans,
                "evaluation_method": "classification",
                "verification_spec": {"allowed_labels": lbls},
                "evaluable_for_accuracy": True,
                "max_tokens": 16,
                "template_family_id": fam,
                "source": "synthetic_deterministic_post_audit_v1",
            }
        )

    # 5. 6 distinct constraint-satisfaction items
    con_specs = [
        ("Sort these numbers in ascending order: 19, 4, 27, 8.", "4, 8, 19, 27", "pa_con_sort1"),
        ("Sort these numbers in descending order: 12, 41, 7, 29.", "41, 29, 12, 7", "pa_con_sort2"),
        ("Sort these integers in ascending order: 105, 18, 63, 2.", "2, 18, 63, 105", "pa_con_sort3"),
        ("Sort these integers in descending order: 55, 9, 88, 31.", "88, 55, 31, 9", "pa_con_sort4"),
        ("List these numbers in ascending order: 44, 15, 92, 6.", "6, 15, 44, 92", "pa_con_sort5"),
        ("List these integers in descending order: 14, 72, 3, 50.", "72, 50, 14, 3", "pa_con_sort6"),
    ]
    for i, (prompt, ans, fam) in enumerate(con_specs):
        items.append(
            {
                "id": f"pa_con_{i:02d}",
                "category": "constraint_satisfaction",
                "prompt": f"{prompt} Output comma-separated numbers only.",
                "reference_answer": ans,
                "evaluation_method": "normalized_exact_match",
                "verification_spec": {},
                "evaluable_for_accuracy": True,
                "max_tokens": 32,
                "template_family_id": fam,
                "source": "synthetic_deterministic_post_audit_v1",
            }
        )

    # Check leakage against all prior corpora
    prior_norms, prior_shingles = _load_prior_norms()
    for it in items:
        n = normalize_prompt_text(it["prompt"])
        assert n not in prior_norms, f"Exact overlap detected on {it['id']}"
        sh = char_shingles(n, 6)
        max_j = max((jaccard_similarity(sh, ps) for ps in prior_shingles), default=0.0)
        assert max_j < 0.85, f"High near-duplicate Jaccard {max_j:.3f} on {it['id']}"

    rng.shuffle(items)
    return items


def _to_bench_item(it: dict[str, Any]) -> BenchmarkItem:
    cat = it["category"]
    cat_mapped = (
        cat
        if cat
        in (
            "arithmetic",
            "logical_reasoning",
            "text_classification",
            "information_extraction",
            "structured_json_generation",
            "basic_coding",
        )
        else "logical_reasoning"
    )
    return BenchmarkItem(
        id=it["id"],
        category=cat_mapped,
        prompt=it["prompt"],
        reference_answer=it["reference_answer"],
        verification_spec=it.get("verification_spec") or {},
        evaluation_method=it.get("evaluation_method", "normalized_exact_match"),
        difficulty="medium",
        max_tokens=int(it.get("max_tokens", 64)),
        dataset_version=POST_AUDIT_CORPUS_VERSION,
    )


def run_post_audit_evaluation(
    *,
    output_dir: Path = Path("results/post_audit_eval_v3"),
    policies: Optional[Sequence[str]] = None,
    max_items: Optional[int] = None,
    max_runtime_seconds: float = 360.0,
    allow_unknown_digests: bool = False,
    schedule_mode: str = "interleaved",
) -> dict[str, Any]:
    """Execute independent post-remediation live benchmark with immutable manifests, canonical hashes & independent grading."""
    if schedule_mode not in {"interleaved", "blocked"}:
        raise ValueError("schedule_mode must be 'interleaved' or 'blocked'.")
    output_dir.mkdir(parents=True, exist_ok=True)
    items = build_post_audit_corpus()
    if max_items is not None:
        items = items[: max(1, int(max_items))]

    sel_policies = list(policies or POST_AUDIT_POLICIES)
    corpus_bytes = ("\n".join(json.dumps(x) for x in items) + "\n").encode("utf-8")
    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()

    corpus_path = output_dir / "corpus.jsonl"
    manifest_path = output_dir / "manifest.json"
    records_path = output_dir / "records.jsonl"

    # Fast pre-flight manifest & corpus validation BEFORE loading heavy neural models
    has_existing_state = corpus_path.exists() or records_path.exists() or manifest_path.exists()
    existing_manifest: Optional[dict[str, Any]] = None
    if has_existing_state:
        if not manifest_path.exists() or not corpus_path.exists():
            raise ValueError("Incompatible or incomplete resume state: missing manifest.json or corpus.jsonl.")
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Recompute canonical manifest SHA-256 directly from stored payload fields to catch field tampering
        stored_sha = existing_manifest.get("run_manifest_sha256")
        check_fields = {k: v for k, v in existing_manifest.items() if k != "run_manifest_sha256"}
        recomputed_existing_sha = hashlib.sha256(
            json.dumps(check_fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        existing_corpus_sha = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
        if (
            stored_sha != recomputed_existing_sha
            or existing_manifest.get("corpus_version") != POST_AUDIT_CORPUS_VERSION
            or existing_manifest.get("evaluator_version") != EVALUATOR_VERSION
            or existing_manifest.get("verification_version") != VERIFICATION_VERSION
            or existing_manifest.get("corpus_sha256") != corpus_sha
            or existing_corpus_sha != corpus_sha
            or existing_manifest.get("policies") != sorted(sel_policies)
            or existing_manifest.get("schedule_mode", "interleaved") != schedule_mode
        ):
            raise ValueError(
                "Incompatible or tampered post-audit evaluation manifest/corpus detected; refusing to mix or overwrite."
            )

    orch = InferenceOrchestrator(
        router_dir=Path("models/router/v1"),
        telemetry_path=None,
        persist_response_cache_default=False,
        semantic_cache_enabled_default=False,
        runtime_mode="neural",
    )
    orch.registry.refresh(orch.engine, force=True)
    reg_entries = orch.registry.get_entries()
    model_digests = {
        m: (reg_entries[m].digest if m in reg_entries and reg_entries[m].digest else "unknown")
        for m in sorted(reg_entries.keys())
    }
    if not allow_unknown_digests and (
        not model_digests or any(not v or v == "unknown" for v in model_digests.values())
    ):
        orch.shutdown(unload_models=False)
        raise ValueError(
            "Incompatible or unknown model digests in candidate registry; set allow_unknown_digests=True only for offline diagnostics."
        )
    manifest_payload = {
        "corpus_version": POST_AUDIT_CORPUS_VERSION,
        "corpus_sha256": corpus_sha,
        "evaluator_version": EVALUATOR_VERSION,
        "verification_version": VERIFICATION_VERSION,
        "policies": sorted(sel_policies),
        "schedule_mode": schedule_mode,
        "total_items_target": len(items),
        "num_ctx": 1024,
        "temperature": 0.0,
        "per_request_timeout_s": 45.0,
        "model_digests": model_digests,
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest_payload["run_manifest_sha256"] = manifest_sha

    if existing_manifest is not None:
        if existing_manifest.get("run_manifest_sha256") != manifest_sha:
            orch.shutdown(unload_models=False)
            raise ValueError("Incompatible run_manifest_sha256 (model digests or config changed) on resume.")
    else:
        corpus_path.write_bytes(corpus_bytes)
        manifest_path.write_bytes((json.dumps(manifest_payload, indent=2) + "\n").encode("utf-8"))

    existing: dict[str, dict[str, Any]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            pol_v = str(obj.get("policy_name", ""))
            item_v = str(obj.get("item_id", ""))
            expected_key = hashlib.sha256(f"{manifest_sha}:{pol_v}:{item_v}".encode("utf-8")).hexdigest()[:24]
            if (
                obj.get("run_manifest_sha256") != manifest_sha
                or obj.get("request_config_key") != expected_key
                or (pol_v, item_v) in seen_pairs
            ):
                orch.shutdown(unload_models=False)
                raise ValueError(
                    "Stale, duplicated, or tampered record entry in records.jsonl (manifest/key mismatch)."
                )
            seen_pairs.add((pol_v, item_v))
            existing[expected_key] = obj

    t_start = time.monotonic()
    interrupted = False

    # Build explicit Latin-square interleaved or contiguous blocked warm steady-state schedule
    schedule: list[tuple[dict[str, Any], str]] = []
    n_pols = len(sel_policies)
    if schedule_mode == "interleaved":
        for i_idx, it in enumerate(items):
            for p_offset in range(n_pols):
                pol = sel_policies[(i_idx + p_offset) % n_pols]
                schedule.append((it, pol))
    else:
        for pol in sel_policies:
            for it in items:
                schedule.append((it, pol))

    try:
        for it, pol in schedule:
            elapsed = time.monotonic() - t_start
            rem_s = max_runtime_seconds - elapsed
            if rem_s <= 2.0:
                interrupted = True
                break
            req_cfg_key = hashlib.sha256(f"{manifest_sha}:{pol}:{it['id']}".encode("utf-8")).hexdigest()[:24]
            if req_cfg_key in existing:
                continue

            is_ver_pol = pol in ("small_first_same_retry", "switching_aware_v2", "neural_residency_fallback")
            vspec = it.get("verification_spec") or {}
            resp = orch.generate(
                query=it["prompt"],
                policy=pol,
                timeout_seconds=max(2.0, min(45.0, rem_s)),
                max_output_tokens=int(it.get("max_tokens", 64)),
                num_ctx=1024,
                temperature=0.0,
                stream=False,
                verification_mode="verified" if is_ver_pol else "none",
                max_attempts=2 if is_ver_pol else 1,
                max_model_transitions=0 if pol == "small_first_same_retry" else (1 if is_ver_pol else 0),
                use_exact_response_cache=False,
                use_semantic_response_cache=False,
                source_text=vspec.get("source_text"),
                allowed_labels=vspec.get("allowed_labels"),
                required_fields=vspec.get("required_keys"),
                expected_json_schema=vspec.get("expected_json_schema"),
            )
            bitem = _to_bench_item(it)
            init_raw: Optional[str] = None
            if resp.attempts and resp.attempts[0].get("response_text") is not None:
                init_raw = str(resp.attempts[0]["response_text"])
                init_eval = evaluate_response(bitem, init_raw).status if init_raw else "incorrect"
            elif resp.attempt_count == 1 and resp.status == "completed" and resp.final_source == "llm_initial":
                init_raw = resp.text
                init_eval = evaluate_response(bitem, init_raw).status if init_raw else "incorrect"
            else:
                init_eval = "unknown"

            final_eval = (
                evaluate_response(bitem, resp.text).status
                if resp.status == "completed" and resp.final_source != "deterministic_solver"
                else ("incorrect" if resp.final_source == "deterministic_solver" else "not_run")
            )
            row = {
                "request_config_key": req_cfg_key,
                "run_manifest_sha256": manifest_sha,
                "evaluator_version": EVALUATOR_VERSION,
                "verification_version": VERIFICATION_VERSION,
                "item_id": it["id"],
                "category": it["category"],
                "template_family_id": it["template_family_id"],
                "policy_name": pol,
                "status": resp.status,
                "initial_model": resp.initial_selected_model or resp.selected_model,
                "final_model": resp.selected_model,
                "final_source": resp.final_source,
                "attempt_count": resp.attempt_count,
                "initial_response_text": init_raw,
                "final_response_text": resp.text,
                "initial_eval_status": init_eval,
                "final_eval_status": final_eval,
                "initial_verification_status": (resp.initial_verification or {}).get("status"),
                "final_verification_status": (resp.final_verification or {}).get("status"),
                "total_user_latency_ms": resp.timing.total_user_latency_ms,
                "sampled_peak_private_mb": resp.actual_resources.sampled_peak_process_tree_private_mb,
                "total_model_switches": resp.total_model_switches,
            }
            existing[req_cfg_key] = row
            with records_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
    finally:
        orch.shutdown(unload_models=False)

    all_rows = list(existing.values())
    by_pol: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_pol.setdefault(r["policy_name"], []).append(r)

    policy_summaries: list[dict[str, Any]] = []
    for pol in sel_policies:
        recs = by_pol.get(pol, [])
        if not recs:
            continue
        n = len(recs)
        init_ok = sum(1 for r in recs if r["initial_eval_status"] == "correct")
        init_unknown = sum(1 for r in recs if r["initial_eval_status"] == "unknown")
        fin_ok = sum(1 for r in recs if r["final_eval_status"] == "correct")
        recov = sum(
            1
            for r in recs
            if r["initial_eval_status"] == "incorrect" and r["final_eval_status"] == "correct"
        )
        dmg = sum(
            1
            for r in recs
            if r["initial_eval_status"] == "correct" and r["final_eval_status"] != "correct"
        )
        if init_unknown == 0:
            assert fin_ok == init_ok + recov - dmg
        lats = [float(r["total_user_latency_ms"]) for r in recs if r["total_user_latency_ms"] is not None]
        rams = [float(r["sampled_peak_private_mb"]) for r in recs if r["sampled_peak_private_mb"] is not None]
        policy_summaries.append(
            {
                "policy": pol,
                "n": n,
                "initial_correct": init_ok,
                "initial_unknown": init_unknown,
                "final_correct": fin_ok,
                "recovered_count": recov,
                "damaged_count": dmg,
                "final_accuracy": round(fin_ok / n, 4),
                "ci95": list(wilson_ci(fin_ok, n)),
                "mean_latency_ms": round(statistics.mean(lats), 2) if lats else None,
                "mean_private_ram_mb": round(statistics.mean(rams), 2) if rams else None,
                "total_switches": sum(int(r.get("total_model_switches") or 0) for r in recs),
            }
        )

    completed_item_sets = [
        {r["item_id"] for r in by_pol.get(pol, []) if r.get("final_eval_status") != "not_run"}
        for pol in sel_policies
        if by_pol.get(pol)
    ]
    shared_all_items = sorted(set.intersection(*completed_item_sets)) if completed_item_sets else []

    # Paired stats vs always_0.5b and always_1.5b with Holm-Bonferroni & clustered bootstrap
    pairwise: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}
    base05 = {r["item_id"]: r for r in by_pol.get("always_0.5b", [])}
    base15 = {r["item_id"]: r for r in by_pol.get("always_1.5b", [])}
    for pol in sel_policies:
        pmap = {r["item_id"]: r for r in by_pol.get(pol, [])}
        if base15 and pol != "always_1.5b":
            shared = sorted(set(pmap.keys()) & set(base15.keys()))
            if shared:
                pc = {k: (pmap[k]["final_eval_status"] == "correct") for k in shared}
                pr = {k: (base15[k]["final_eval_status"] == "correct") for k in shared}
                cids = [pmap[k]["template_family_id"] for k in shared]
                mc = paired_mcnemar_comparison(pc, pr)
                ni = paired_accuracy_non_inferiority(
                    [(1 if pc[k] else 0, 1 if pr[k] else 0) for k in shared],
                    margin=-0.05,
                    cluster_ids=cids,
                )
                lci = paired_bootstrap_diff_ci(
                    [(float(pmap[k]["total_user_latency_ms"]), float(base15[k]["total_user_latency_ms"])) for k in shared],
                    cluster_ids=cids,
                )
                key = f"{pol}_vs_always_1.5b"
                raw_pvals[key] = float(mc.get("exact_mcnemar_p_value") if mc.get("exact_mcnemar_p_value") is not None else 1.0)
                pairwise[key] = {"mcnemar": mc, "non_inferiority": ni, "latency_diff_ms": lci}
        if base05 and pol != "always_0.5b":
            shared = sorted(set(pmap.keys()) & set(base05.keys()))
            if shared:
                pc0 = {k: (pmap[k]["final_eval_status"] == "correct") for k in shared}
                pr0 = {k: (base05[k]["final_eval_status"] == "correct") for k in shared}
                mc = paired_mcnemar_comparison(pc0, pr0)
                key = f"{pol}_vs_always_0.5b"
                raw_pvals[key] = float(mc.get("exact_mcnemar_p_value") if mc.get("exact_mcnemar_p_value") is not None else 1.0)
                pairwise[key] = {"mcnemar": mc}

    adj_pvals = holm_bonferroni_adjust(raw_pvals)
    for k, adj in adj_pvals.items():
        if k in pairwise:
            pairwise[k]["holm_bonferroni_p"] = adj

    summary = {
        "corpus_version": POST_AUDIT_CORPUS_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "verification_version": VERIFICATION_VERSION,
        "run_manifest_sha256": manifest_sha,
        "corpus_sha256": corpus_sha,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schedule_mode": schedule_mode,
        "total_items_target": len(items),
        "shared_paired_items_count": len(shared_all_items),
        "interrupted": interrupted,
        "counterbalanced_schedule": schedule_mode == "interleaved",
        "policy_summaries": policy_summaries,
        "pairwise_vs_baselines": pairwise,
    }
    (output_dir / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    return summary


def regrade_post_audit_archive(
    *,
    source_dir: Path = Path("docs/audit_v101/post_audit_eval_v2"),
    output_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Read-only regrade of immutable archived records under current EVALUATOR_VERSION without altering source artifacts."""
    corpus_items = {
        str(obj["id"]): obj
        for line in (source_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for obj in [json.loads(line)]
    }
    records = [
        json.loads(line)
        for line in (source_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    diffs: list[dict[str, Any]] = []
    by_pol: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        item = _to_bench_item(corpus_items[str(rec["item_id"])])
        init_txt = rec.get("initial_response_text")
        fin_txt = rec.get("final_response_text")
        new_init = (
            evaluate_response(item, str(init_txt)).status
            if init_txt is not None and str(init_txt)
            else ("incorrect" if init_txt is not None else "unknown")
        )
        new_fin = (
            evaluate_response(item, str(fin_txt)).status
            if rec.get("status") == "completed" and rec.get("final_source") != "deterministic_solver"
            else ("incorrect" if rec.get("final_source") == "deterministic_solver" else "not_run")
        )
        if new_init != rec.get("initial_eval_status") or new_fin != rec.get("final_eval_status"):
            diffs.append(
                {
                    "item_id": rec["item_id"],
                    "policy_name": rec["policy_name"],
                    "old_initial_eval": rec.get("initial_eval_status"),
                    "new_initial_eval": new_init,
                    "old_final_eval": rec.get("final_eval_status"),
                    "new_final_eval": new_fin,
                }
            )
        regraded_rec = dict(rec)
        regraded_rec["regraded_initial_eval_status"] = new_init
        regraded_rec["regraded_final_eval_status"] = new_fin
        by_pol.setdefault(str(rec["policy_name"]), []).append(regraded_rec)

    pol_summaries = []
    for pol, recs in sorted(by_pol.items()):
        n = len(recs)
        fin_ok = sum(1 for r in recs if r["regraded_final_eval_status"] == "correct")
        init_ok = sum(1 for r in recs if r["regraded_initial_eval_status"] == "correct")
        pol_summaries.append(
            {
                "policy": pol,
                "n": n,
                "initial_correct": init_ok,
                "final_correct": fin_ok,
                "final_accuracy": round(fin_ok / n, 4) if n else 0.0,
            }
        )

    report = {
        "source_dir": str(source_dir),
        "regraded_with_evaluator_version": EVALUATOR_VERSION,
        "total_records": len(records),
        "changed_grade_count": len(diffs),
        "grade_diffs": diffs,
        "policy_summaries": pol_summaries,
    }
    if output_path is not None:
        output_path.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


if __name__ == "__main__":
    print(json.dumps(run_post_audit_evaluation(), indent=2))
