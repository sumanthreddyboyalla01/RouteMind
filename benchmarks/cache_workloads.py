"""Controlled Phase 5 caching benchmark & adversarial equivalence workloads (Tasks L & R)."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

import numpy as np

from backend.caching.validation import default_cache_adversarial_cases, run_semantic_cache_adversarial_suite
from backend.orchestration.orchestrator import InferenceOrchestrator


def run_live_cache_stage(
    orch: InferenceOrchestrator,
    embed_fn: Optional[Callable[[str], np.ndarray]] = None,
) -> dict[str, Any]:
    """Run Task R Stage 3: exact repeat vs paraphrase vs adversarial traps + expiration."""
    dev_cases, heldout_cases = default_cache_adversarial_cases()
    fn = embed_fn
    if fn is None and orch.predictor is not None:
        fn = lambda text: orch.predictor.embedding_provider.embed_texts([text], use_cache=True).vectors[0]  # noqa: E731

    dev_report = run_semantic_cache_adversarial_suite(fn, similarity_threshold=0.72, cases=dev_cases) if fn else None
    heldout_report = run_semantic_cache_adversarial_suite(fn, similarity_threshold=0.72, cases=heldout_cases) if fn else None

    # Live exact cache speedup probe on a real deterministic query
    probe_q = "What is 14 multiplied by 13? Output only the integer."
    r_cold = orch.generate(
        query=probe_q,
        policy="adaptive",
        max_output_tokens=32,
        use_exact_response_cache=True,
        persist_response_cache=False,
        namespace="bench_cache_stage",
    )
    r_warm = orch.generate(
        query=probe_q,
        policy="adaptive",
        max_output_tokens=32,
        use_exact_response_cache=True,
        persist_response_cache=False,
        namespace="bench_cache_stage",
    )

    # Privacy check: sensitive query must NOT be admitted into exact/semantic cache
    r_priv = orch.generate(
        query="Summarize the password secret rule in one short sentence.",
        policy="adaptive",
        max_output_tokens=32,
        use_exact_response_cache=True,
        namespace="bench_cache_stage",
    )

    return {
        "exact_miss_vs_hit": {
            "miss_status": r_cold.status,
            "miss_source": r_cold.final_source,
            "miss_total_ms": r_cold.timing.total_user_latency_ms,
            "hit_status": r_warm.status,
            "hit_source": r_warm.final_source,
            "hit_cache_status": r_warm.response_cache_status,
            "hit_total_ms": r_warm.timing.total_user_latency_ms,
            "hit_lookup_ms": r_warm.timing.response_cache_lookup_ms,
        },
        "privacy_boundary_check": {
            "admission_status": r_priv.cache_admission_status,
            "blocked_correctly": r_priv.cache_admission_status == "sensitive_or_confidential_content",
        },
        "semantic_adversarial_dev": dev_report,
        "semantic_adversarial_heldout": heldout_report,
    }
