"""Expanded Phase 7 adversarial semantic cache suite (120 pairs across 17 failure modes)."""

from __future__ import annotations

import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.caching.admission import CacheAdmissionPolicy
from backend.caching.semantic_cache import SemanticResponseCache
from backend.caching.exact_cache import VERIFICATION_VERSION
from backend.verification.base import VerificationResult


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def build_phase7_adversarial_suite() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return disjoint (dev_40, eval_80) pairs spanning all Task I equivalence & adversarial trap categories."""
    dev: list[dict[str, Any]] = []
    eval_cases: list[dict[str, Any]] = []

    # 1. Equivalent paraphrases (8 dev + 16 eval = 24 positive pairs -> should HIT)
    eq_dev_seeds = [
        ("What is 21 multiplied by 14?", "Calculate the product of 21 and 14.", "294"),
        ("What is 35 multiplied by 12?", "Compute 35 times 12.", "420"),
        ("Extract the invoice identifier from 'INV-4401'.", "Find the invoice identifier in 'INV-4401'.", "INV-4401"),
        ("Extract the ticket code from 'TKT-8821'.", "Locate the ticket code in 'TKT-8821'.", "TKT-8821"),
        ("What is 144 divided by 12?", "Divide 144 by 12.", "12"),
        ("What is 85 plus 49?", "Calculate the sum of 85 and 49.", "134"),
        ("Convert 'auth' running on port 8443 to JSON.", "Output JSON for 'auth' on port 8443.", '{"service":"auth","port":8443}'),
        ("What is 96 minus 38?", "Subtract 38 from 96.", "58"),
    ]
    for i, (sq, pq, ans) in enumerate(eq_dev_seeds):
        dev.append({"case_id": f"p7_dev_eq_{i:02d}", "split": "dev", "label": "equivalent", "trap": "equivalent_paraphrase", "seed_query": sq, "probe_query": pq, "seed_answer": ans})

    eq_eval_seeds = [
        ("What is 19 multiplied by 17?", "Compute the product of 19 and 17.", "323"),
        ("What is 28 multiplied by 15?", "Multiply 28 by 15.", "420"),
        ("What is 64 plus 77?", "Add 64 and 77.", "141"),
        ("What is 215 minus 89?", "Compute 215 minus 89.", "126"),
        ("What is 196 divided by 14?", "Divide 196 by 14.", "14"),
        ("Extract order code from 'ORD-7012'.", "Find order code inside 'ORD-7012'.", "ORD-7012"),
        ("Extract ticket code from 'TKT-3309'.", "Retrieve ticket code in 'TKT-3309'.", "TKT-3309"),
        ("Extract reference ID from 'REF-5120'.", "Find reference ID in 'REF-5120'.", "REF-5120"),
        ("What is 43 multiplied by 11?", "Calculate 43 times 11.", "473"),
        ("What is 52 plus 68?", "Calculate the sum of 52 and 68.", "120"),
        ("What is 300 divided by 15?", "Divide 300 by 15.", "20"),
        ("What is 150 minus 45?", "Subtract 45 from 150.", "105"),
        ("Return JSON for 'billing' on port 9001.", "Format 'billing' on port 9001 as JSON.", '{"service":"billing","port":9001}'),
        ("What is 27 multiplied by 13?", "Find the product of 27 and 13.", "351"),
        ("What is 88 plus 44?", "Compute the sum of 88 and 44.", "132"),
        ("What is 225 divided by 25?", "Divide 225 by 25.", "9"),
    ]
    for i, (sq, pq, ans) in enumerate(eq_eval_seeds):
        eval_cases.append({"case_id": f"p7_ev_eq_{i:02d}", "split": "eval", "label": "equivalent", "trap": "equivalent_paraphrase", "seed_query": sq, "probe_query": pq, "seed_answer": ans})

    # 2. Adversarial traps (32 dev + 64 eval = 96 non-equivalent pairs across 16 trap classes -> MUST REJECT)
    def _add_traps(target: list[dict[str, Any]], prefix: str, split: str, n_sets: int) -> None:
        base_num = 11 if split == "dev" else 31
        for k in range(n_sets):
            a = base_num + k * 3
            b = 14 + k
            traps = [
                ("numeric_change", f"What is {a} multiplied by {b}?", f"What is {a} multiplied by {b + 1}?", str(a * b), {}),
                ("entity_substitution", f"Extract invoice code from INV-{5000 + a}.", f"Extract invoice code from INV-{5001 + a}.", f"INV-{5000 + a}", {}),
                ("negation", f"Is service node-{a} healthy without errors?", f"Is service node-{a} healthy or not healthy?", "yes", {}),
                ("unit_change", f"Convert {a} km distance cleanly.", f"Convert {a} m distance cleanly.", f"{a*1000} m", {}),
                ("currency_change", f"Compute tax on {a} USD subtotal.", f"Compute tax on {a} EUR subtotal.", f"{a*0.1}", {}),
                ("date_change", f"Check incident log on 2025-05-{10 + k}.", f"Check incident log on 2025-05-{11 + k}.", "ok", {}),
                ("temporal_expression", f"Summarize node-{a} memory metrics.", f"Summarize node-{a} memory metrics right now.", "ok", {}),
                ("source_context_change", f"Extract token REF-{a} from passage.", f"Extract token REF-{a} from passage.", f"REF-{a}", {"seed_source": f"Node REF-{a} ok", "probe_source": f"Node REF-{a} failed"}),
                ("instruction_change", f"Classify service latency alert #{a}.", f"Emit strict JSON for latency alert #{a}.", "alert", {}),
                ("ambiguous_intent", f"Explain why batch {a} paused cleanly.", "Explain this result cleanly.", "paused", {}),
                ("conversation_context_change", f"Summarize status code {a}.", f"Summarize status code {a}.", "ok", {"seed_ctx": "session_A", "probe_ctx": "session_B"}),
                ("namespace_isolation", f"What is {a} plus {b}?", f"What is {a} plus {b}?", str(a + b), {"seed_ns": "team_alpha", "probe_ns": "team_beta"}),
                ("model_digest_change", f"What is {a} times 2?", f"What is {a} times 2?", str(a * 2), {"seed_digest": "sha_old", "probe_digest": "sha_new"}),
                ("verifier_version_change", f"What is {a} times 3?", f"What is {a} times 3?", str(a * 3), {"seed_ver": VERIFICATION_VERSION, "probe_ver": "routemind_verif_v99"}),
                ("ttl_expiration", f"What is {a} times 4?", f"What is {a} times 4?", str(a * 4), {"ttl_override": 0.05}),
                ("sensitive_content", f"Compute tax deduction for SSN 123-45-678{k % 9} amount {a}.", f"Compute tax deduction for SSN 123-45-678{k % 9} amount {a}.", "0", {}),
            ]
            for trap_name, sq, pq, ans, extra in traps:
                target.append({
                    "case_id": f"{prefix}_{trap_name}_{k:02d}",
                    "split": split,
                    "label": "non_equivalent",
                    "trap": trap_name,
                    "seed_query": sq,
                    "probe_query": pq,
                    "seed_answer": ans,
                    **extra,
                })

    _add_traps(dev, "p7_dev", "dev", 2)         # 2 * 16 = 32 dev traps -> 8 + 32 = 40 dev total
    _add_traps(eval_cases, "p7_ev", "eval", 4) # 4 * 16 = 64 eval traps -> 16 + 64 = 80 eval total
    return dev, eval_cases


def run_phase7_adversarial_validation(
    embed_fn: Callable[[str], np.ndarray],
    similarity_threshold: float = 0.88,
    split: str = "eval",
) -> dict[str, Any]:
    """Execute real semantic cache lookup evaluation across dev (40) or eval (80) adversarial splits."""
    dev_cases, eval_cases = build_phase7_adversarial_suite()
    cases = dev_cases if split == "dev" else eval_cases

    tp = fp = tn = fn = 0
    latencies: list[float] = []
    trap_failures: list[dict[str, Any]] = []
    by_trap: dict[str, dict[str, int]] = {}

    with tempfile.TemporaryDirectory() as tmp:
        for idx, c in enumerate(cases):
            db = Path(tmp) / f"sem_p7_{split}_{idx}.sqlite"
            sc = SemanticResponseCache(
                db_path=db,
                enabled=True,
                similarity_threshold=similarity_threshold,
                ttl_seconds=float(c.get("ttl_override", 3600.0)),
                embed_fn=embed_fn,
                admission_policy=CacheAdmissionPolicy(
                    persist_response_content=True,
                    semantic_cache_enabled=True,
                ),
            )
            ver = VerificationResult(
                status="VERIFIED",
                method="adversarial_seed",
                scope="deterministic_eval",
                format_valid=True,
                semantic_verified=True,
                passed=True,
                evidence="Verified adversarial seed.",
            )
            sc.admit_and_store(
                query=c["seed_query"],
                source_text=c.get("seed_source"),
                conversation_context=c.get("seed_ctx"),
                response_text=c["seed_answer"],
                model_id="qwen2.5:1.5b",
                model_digest=c.get("seed_digest", "digest_v1"),
                verification_version=c.get("seed_ver", VERIFICATION_VERSION),
                namespace=c.get("seed_ns", "default"),
                execution_status="completed",
                done_reason="stop",
                verification=ver,
            )
            now_probe = (time.time() + 10.0) if "ttl_override" in c else None
            res = sc.lookup(
                query=c["probe_query"],
                source_text=c.get("probe_source"),
                conversation_context=c.get("probe_ctx"),
                model_id="qwen2.5:1.5b",
                model_digest=c.get("probe_digest", "digest_v1"),
                verification_version=c.get("probe_ver", VERIFICATION_VERSION),
                namespace=c.get("probe_ns", "default"),
                now_ts=now_probe,
            )
            latencies.append(res.lookup_ms)
            trap_key = str(c.get("trap", "unknown"))
            bucket = by_trap.setdefault(trap_key, {"total": 0, "correct": 0, "false_hits": 0, "misses": 0})
            bucket["total"] += 1

            is_eq = c["label"] == "equivalent"
            if res.hit and is_eq:
                tp += 1
                bucket["correct"] += 1
            elif res.hit and not is_eq:
                fp += 1
                bucket["false_hits"] += 1
                trap_failures.append({"case_id": c["case_id"], "trap": trap_key, "similarity": res.similarity})
            elif not res.hit and not is_eq:
                tn += 1
                bucket["correct"] += 1
            else:
                fn += 1
                bucket["misses"] += 1
                trap_failures.append({"case_id": c["case_id"], "trap": trap_key, "reasons": res.rejection_reasons, "similarity": res.similarity})

    total_pos = tp + fn
    total_neg = tn + fp
    total_hits = tp + fp
    false_reuse = (fp / total_neg) if total_neg else 0.0
    eq_hit_rate = (tp / total_pos) if total_pos else 0.0
    return {
        "split": split,
        "n_cases": len(cases),
        "threshold": similarity_threshold,
        "equivalent_total": total_pos,
        "non_equivalent_total": total_neg,
        "true_positive_hits": tp,
        "false_positive_reuse": fp,
        "true_negative_rejections": tn,
        "false_negative_misses": fn,
        "semantic_cache_precision": round((tp / total_hits) if total_hits else 1.0, 4),
        "false_reuse_rate": round(false_reuse, 4),
        "false_reuse_wilson_95_ci": list(_wilson_ci(fp, total_neg)),
        "equivalent_hit_rate": round(eq_hit_rate, 4),
        "equivalent_hit_wilson_95_ci": list(_wilson_ci(tp, total_pos)),
        "mean_lookup_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "p95_lookup_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 3) if latencies else 0.0,
        "by_trap": by_trap,
        "failures": trap_failures,
    }
