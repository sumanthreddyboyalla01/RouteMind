"""Conservative semantic response grounding verifier (lightweight local checks only).

Important disclaimer: Cosine embedding similarity alone NEVER proves entailment or factual
correctness. This verifier detects explicit numerical/negation contradictions against supplied
source text and optionally computes advisory MiniLM cosine overlap without marking general
answers as VERIFIED.
"""

from __future__ import annotations

import re
import time
from typing import Any, Optional

import numpy as np

from backend.verification.base import BaseVerifier, VerificationContext, VerificationResult
from backend.verification.extraction import extract_source_text_from_context

_NEGATION_WORDS = frozenset({"no", "not", "never", "neither", "cannot", "can't", "won't", "none"})


class SemanticGroundingVerifier(BaseVerifier):
    """Advisory semantic contradiction / overlap verifier reusing existing local embeddings."""

    name = "semantic_grounding_verifier"

    def __init__(self, embedding_provider: Optional[Any] = None) -> None:
        self.embedding_provider = embedding_provider

    def supports(self, ctx: VerificationContext) -> bool:
        return bool(ctx.allow_semantic_embedding_check or extract_source_text_from_context(ctx))

    def verify(self, ctx: VerificationContext) -> VerificationResult:
        t0 = time.perf_counter()
        source = extract_source_text_from_context(ctx)
        if source is None:
            return VerificationResult(
                status="UNSUPPORTED",
                method=self.name,
                scope="semantic_overlap_uncertain",
                format_valid=None,
                semantic_verified=False,
                passed=None,
                evidence="Semantic verification unsupported without supplied source context.",
                failure_categories=["unsupported_verification"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=1.0,
            )

        # 1. Check hard numerical contradiction against supplied source numbers
        src_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", source))
        resp_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", ctx.response_text))
        ungrounded_nums = resp_nums - src_nums
        if src_nums and ungrounded_nums and len(resp_nums) <= 6:
            return VerificationResult(
                status="INVALID",
                method=self.name,
                scope="semantic_overlap_uncertain",
                format_valid=True,
                semantic_verified=False,
                passed=False,
                evidence=f"Response introduces numbers {sorted(ungrounded_nums)} absent from supplied source {sorted(src_nums)}.",
                failure_categories=["semantic_inconsistency"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.15,
                recovery_recommended=True,
            )

        # 2. Optional MiniLM cosine similarity (strictly advisory, NEVER marked VERIFIED)
        cos_sim: Optional[float] = None
        if ctx.allow_semantic_embedding_check and self.embedding_provider is not None:
            try:
                batch = self.embedding_provider.embed_texts([source, ctx.response_text], use_cache=True)
                v0 = np.asarray(batch.vectors[0], dtype=np.float32)
                v1 = np.asarray(batch.vectors[1], dtype=np.float32)
                denom = float(np.linalg.norm(v0) * np.linalg.norm(v1))
                cos_sim = float(np.dot(v0, v1) / denom) if denom > 1e-8 else 0.0
            except Exception:
                cos_sim = None

        src_neg = bool(set(re.findall(r"\b\w+\b", source.lower())) & _NEGATION_WORDS)
        resp_neg = bool(set(re.findall(r"\b\w+\b", ctx.response_text.lower())) & _NEGATION_WORDS)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if cos_sim is not None and cos_sim < 0.15 and src_neg != resp_neg:
            return VerificationResult(
                status="UNCERTAIN",
                method=self.name,
                scope="semantic_overlap_uncertain",
                format_valid=True,
                semantic_verified=False,
                passed=None,
                evidence=f"Low embedding similarity ({cos_sim:.3f}) with negation polarity mismatch against source.",
                failure_categories=["semantic_inconsistency"],
                verification_latency_ms=lat_ms,
                uncertainty=0.75,
                recovery_recommended=True,
                details={"cosine_similarity": cos_sim},
            )

        return VerificationResult(
            status="UNCERTAIN",
            method=self.name,
            scope="semantic_overlap_uncertain",
            format_valid=True,
            semantic_verified=False,
            passed=None,
            evidence=(
                f"Advisory grounding check completed (cosine={cos_sim:.3f}); embedding similarity does not prove entailment."
                if cos_sim is not None
                else "No hard numerical contradiction detected in supplied source; entailment unverified."
            ),
            failure_categories=["unverified_factual_statement"],
            verification_latency_ms=lat_ms,
            uncertainty=0.45,
            recovery_recommended=False,
            details={"cosine_similarity": cos_sim},
        )
