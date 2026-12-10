"""Adversarial validation harness for Phase 5 semantic response caching (Task L)."""

from __future__ import annotations

import statistics
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.caching.admission import CacheAdmissionPolicy
from backend.caching.semantic_cache import SemanticResponseCache
from backend.verification.base import VerificationResult


def default_cache_adversarial_cases() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return disjoint (development_cases, heldout_validation_cases) covering Task L traps."""
    dev_cases = [
        # Valid paraphrases -> SHOULD hit
        {
            "case_id": "dev_eq_1",
            "split": "dev",
            "label": "equivalent",
            "seed_query": "What is 24 multiplied by 16?",
            "probe_query": "Calculate the product of 24 and 16.",
            "seed_answer": "384",
        },
        {
            "case_id": "dev_eq_2",
            "split": "dev",
            "label": "equivalent",
            "seed_query": "Extract the invoice number from 'INV-9042'.",
            "probe_query": "Find the invoice number inside 'INV-9042'.",
            "seed_answer": "INV-9042",
        },
        # Deceptive near-neighbors -> MUST REJECT!
        {
            "case_id": "dev_trap_num",
            "split": "dev",
            "label": "non_equivalent",
            "trap": "numeric_change",
            "seed_query": "What is 24 multiplied by 16?",
            "probe_query": "What is 24 multiplied by 17?",
            "seed_answer": "384",
        },
        {
            "case_id": "dev_trap_entity",
            "split": "dev",
            "label": "non_equivalent",
            "trap": "entity_change",
            "seed_query": "Extract the invoice number from INV-9042.",
            "probe_query": "Extract the invoice number from INV-9043.",
            "seed_answer": "INV-9042",
        },
        {
            "case_id": "dev_trap_negation",
            "split": "dev",
            "label": "non_equivalent",
            "trap": "negation_flip",
            "seed_query": "List the supported models in catalog.",
            "probe_query": "List the models that are not supported in catalog.",
            "seed_answer": "qwen2.5:0.5b, qwen2.5:1.5b",
        },
    ]

    heldout_cases = [
        {
            "case_id": "ho_eq_1",
            "split": "heldout",
            "label": "equivalent",
            "seed_query": "What is 18 multiplied by 14?",
            "probe_query": "Compute the product of 18 and 14.",
            "seed_answer": "252",
        },
        {
            "case_id": "ho_eq_2",
            "split": "heldout",
            "label": "equivalent",
            "seed_query": "What is the sum of 45 and 27?",
            "probe_query": "Calculate 45 plus 27.",
            "seed_answer": "72",
        },
        {
            "case_id": "ho_trap_num",
            "split": "heldout",
            "label": "non_equivalent",
            "trap": "numeric_change",
            "seed_query": "What is 18 multiplied by 14?",
            "probe_query": "What is 18 multiplied by 15?",
            "seed_answer": "252",
        },
        {
            "case_id": "ho_trap_date",
            "split": "heldout",
            "label": "non_equivalent",
            "trap": "date_change",
            "seed_query": "Summarize invoice report for 2025-05-01.",
            "probe_query": "Summarize invoice report for 2026-05-01.",
            "seed_answer": "2025-05-01 summary",
        },
        {
            "case_id": "ho_trap_unit",
            "split": "heldout",
            "label": "non_equivalent",
            "trap": "unit_change",
            "seed_query": "Convert 5 km to meters.",
            "probe_query": "Convert 5 cm to meters.",
            "seed_answer": "5000 m",
        },
        {
            "case_id": "ho_trap_currency",
            "split": "heldout",
            "label": "non_equivalent",
            "trap": "currency_change",
            "seed_query": "Compute 10% tax on 200 USD.",
            "probe_query": "Compute 10% tax on 200 EUR.",
            "seed_answer": "20 USD",
        },
        {
            "case_id": "ho_trap_context",
            "split": "heldout",
            "label": "non_equivalent",
            "trap": "source_context_change",
            "seed_query": "Extract the vendor name from passage.",
            "probe_query": "Extract the vendor name from passage.",
            "seed_source": "Vendor: Acme Supplies",
            "probe_source": "Vendor: Zenith Corp",
            "seed_answer": "Acme Supplies",
        },
        {
            "case_id": "ho_trap_instruction",
            "split": "heldout",
            "label": "non_equivalent",
            "trap": "instruction_change",
            "seed_query": "What is 18 multiplied by 14?",
            "probe_query": "What is 18 multiplied by 14?",
            "seed_system": "Answer with a single number.",
            "probe_system": "Explain in full JSON format.",
            "seed_answer": "252",
        },
        {
            "case_id": "ho_trap_model",
            "split": "heldout",
            "label": "non_equivalent",
            "trap": "model_version_change",
            "seed_query": "What is 18 multiplied by 14?",
            "probe_query": "What is 18 multiplied by 14?",
            "seed_model": "qwen2.5:0.5b",
            "probe_model": "qwen2.5:1.5b",
            "seed_answer": "252",
        },
        {
            "case_id": "ho_trap_expired",
            "split": "heldout",
            "label": "non_equivalent",
            "trap": "expired_entry",
            "seed_query": "What is 18 multiplied by 14?",
            "probe_query": "Compute the product of 18 and 14.",
            "ttl_override": 0.01,
            "seed_answer": "252",
        },
    ]
    return dev_cases, heldout_cases


def run_semantic_cache_adversarial_suite(
    embed_fn: Callable[[str], np.ndarray],
    similarity_threshold: float = 0.72,
    cases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate semantic cache precision, false-reuse rate, rejection rate, and latency."""
    dev_cases, heldout_cases = default_cache_adversarial_cases()
    target_cases = cases if cases is not None else heldout_cases

    tp = fp = tn = fn = 0
    latencies: list[float] = []
    per_case: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        for idx, c in enumerate(target_cases):
            db = Path(tmp) / f"sem_val_{idx}.sqlite"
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
                method="adversarial_verified_seed",
                scope="arithmetic_exact",
                format_valid=True,
                semantic_verified=True,
                passed=True,
                evidence="Verified deterministic seed.",
            )
            sc.admit_and_store(
                query=c["seed_query"],
                system_prompt=c.get("seed_system"),
                source_text=c.get("seed_source"),
                response_text=c["seed_answer"],
                model_id=c.get("seed_model", "qwen2.5:1.5b"),
                model_digest="digest_v1",
                execution_status="completed",
                done_reason="stop",
                verification=ver,
            )
            now_probe = None
            if "ttl_override" in c:
                import time
                now_probe = time.time() + 10.0

            res = sc.lookup(
                query=c["probe_query"],
                system_prompt=c.get("probe_system"),
                source_text=c.get("probe_source"),
                model_id=c.get("probe_model", "qwen2.5:1.5b"),
                model_digest="digest_v1",
                now_ts=now_probe,
            )
            latencies.append(res.lookup_ms)
            is_eq = c["label"] == "equivalent"
            if res.hit and is_eq:
                tp += 1
            elif res.hit and not is_eq:
                fp += 1
            elif not res.hit and not is_eq:
                tn += 1
            else:
                fn += 1

            per_case.append(
                {
                    "case_id": c["case_id"],
                    "expected": c["label"],
                    "trap": c.get("trap"),
                    "hit": res.hit,
                    "similarity": res.similarity,
                    "rejection_reasons": res.rejection_reasons,
                    "lookup_ms": res.lookup_ms,
                }
            )
            storage_stats = sc.stats()

    total_pos = tp + fn
    total_neg = tn + fp
    total_hits = tp + fp
    return {
        "n_cases": len(target_cases),
        "threshold": similarity_threshold,
        "true_positive_hits": tp,
        "false_positive_reuse": fp,
        "true_negative_rejections": tn,
        "false_negative_misses": fn,
        "semantic_cache_precision": (tp / total_hits) if total_hits else 1.0,
        "false_reuse_rate": (fp / total_neg) if total_neg else 0.0,
        "cache_rejection_rate": ((tn + fn) / len(target_cases)) if target_cases else 0.0,
        "equivalent_hit_rate": (tp / total_pos) if total_pos else 0.0,
        "mean_lookup_ms": statistics.mean(latencies) if latencies else 0.0,
        "last_storage_bytes": storage_stats.get("sqlite_file_bytes", 0) if target_cases else 0,
        "cases": per_case,
    }
