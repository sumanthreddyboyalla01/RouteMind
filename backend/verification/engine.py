"""Verifier registry and unified response VerificationEngine."""

from __future__ import annotations

import time
from typing import Optional

from pydantic import BaseModel

from backend.verification.base import VerificationContext, VerificationMode, VerificationResult
from backend.verification.general import GeneralResponseVerifier
from backend.verification.registry import VerificationRegistry
from backend.verification.semantic import SemanticGroundingVerifier
from backend.verification.taxonomy import ResponseFailureCategory


class VerificationPolicyConfig(BaseModel):
    """Configures how verification verdicts translate into acceptance vs recovery."""

    mode: VerificationMode = "verified"
    treat_uncertain_as_recoverable: bool = False
    allow_semantic_embedding_check: bool = False
    arithmetic_tolerance: float = 1e-4


class VerificationEngine:
    """Runs general structural checks plus applicable domain verifiers safely and deterministically."""

    def __init__(
        self,
        registry: Optional[VerificationRegistry] = None,
        policy: Optional[VerificationPolicyConfig] = None,
    ) -> None:
        self.policy = policy or VerificationPolicyConfig()
        self.registry = registry or VerificationRegistry.default(
            arithmetic_tolerance=self.policy.arithmetic_tolerance
        )
        self.general = GeneralResponseVerifier()

    def verify(
        self,
        ctx: VerificationContext,
        mode_override: Optional[VerificationMode] = None,
    ) -> VerificationResult:
        t0 = time.perf_counter()
        mode = mode_override or self.policy.mode
        if mode == "none":
            return VerificationResult(
                status="UNSUPPORTED",
                method="verification_disabled",
                scope="unsupported",
                format_valid=None,
                semantic_verified=False,
                passed=None,
                evidence="Verification skipped (mode='none').",
                failure_categories=[],
                verification_latency_ms=0.0,
                uncertainty=1.0,
                recovery_recommended=False,
            )

        gen_res = self.general.verify(ctx)
        if gen_res.status == "INVALID":
            return gen_res

        applicable = [
            v
            for v in self.registry.get_applicable(ctx)
            if not (isinstance(v, SemanticGroundingVerifier) and not ctx.allow_semantic_embedding_check and not ctx.source_text)
        ]

        if not applicable:
            # Explicit open-ended / general prompt: format valid, factual truth UNKNOWN -> UNCERTAIN
            return VerificationResult(
                status="UNCERTAIN",
                method=gen_res.method,
                scope="format_only_not_factual",
                format_valid=True,
                semantic_verified=False,
                passed=None,
                evidence="No deterministic verifier supports this query; format passed, factual correctness unverified.",
                failure_categories=["unsupported_verification"],
                verification_latency_ms=(time.perf_counter() - t0) * 1000.0,
                uncertainty=0.65,
                recovery_recommended=False,
                details={"sub_results": [gen_res.model_dump()]},
            )

        sub_results: list[VerificationResult] = [gen_res]
        for v in applicable:
            try:
                sub_results.append(v.verify(ctx))
            except Exception as exc:
                sub_results.append(
                    VerificationResult(
                        status="ERROR",
                        method=v.name,
                        scope="unsupported",
                        format_valid=None,
                        semantic_verified=False,
                        passed=False,
                        evidence=f"Verifier error: {exc}",
                        failure_categories=["unsupported_verification"],
                        uncertainty=1.0,
                        recovery_recommended=False,
                    )
                )

        # Combine all sub-results conservatively: any INVALID overrides; else any ERROR blocks VERIFIED;
        # else VERIFIED only if at least one domain verifier proved semantic verification cleanly.
        domain_results = sub_results[1:]
        invalid = [r for r in sub_results if r.status == "INVALID"]
        errors = [r for r in sub_results if r.status == "ERROR"]
        verified = [r for r in domain_results if r.status == "VERIFIED"]
        uncertain = [r for r in domain_results if r.status == "UNCERTAIN"]

        all_failures: list[ResponseFailureCategory] = []
        for r in sub_results:
            for c in r.failure_categories:
                if c not in all_failures:
                    all_failures.append(c)

        req_breakdown = [
            {
                "method": r.method,
                "scope": r.scope,
                "status": r.status,
                "format_valid": r.format_valid,
                "semantic_verified": r.semantic_verified,
            }
            for r in sub_results
        ]
        det_ans = next((r.deterministic_answer for r in domain_results if r.deterministic_answer is not None), None)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        if invalid:
            primary = invalid[0]
            return VerificationResult(
                status="INVALID",
                method="+".join(r.method for r in sub_results),
                scope=primary.scope,
                format_valid=all(r.format_valid is not False for r in sub_results),
                semantic_verified=False,
                passed=False,
                evidence=" || ".join(r.evidence for r in invalid),
                failure_categories=all_failures,
                verification_latency_ms=lat_ms,
                uncertainty=min((r.uncertainty for r in invalid if r.uncertainty is not None), default=0.05),
                recovery_recommended=(mode != "advisory"),
                deterministic_answer=det_ans,
                details={
                    "requirement_results": req_breakdown,
                    "sub_results": [r.model_dump() for r in sub_results],
                },
            )

        if errors:
            return VerificationResult(
                status="ERROR",
                method="+".join(r.method for r in sub_results),
                scope=errors[0].scope,
                format_valid=False if any(r.format_valid is False for r in sub_results) else None,
                semantic_verified=False,
                passed=False,
                evidence=" || ".join(r.evidence for r in errors),
                failure_categories=all_failures,
                verification_latency_ms=lat_ms,
                uncertainty=1.0,
                recovery_recommended=False,
                details={
                    "requirement_results": req_breakdown,
                    "sub_results": [r.model_dump() for r in sub_results],
                },
            )

        if (
            verified
            and all(r.format_valid is not False for r in sub_results)
            and not any(
                r.status == "UNCERTAIN" and "unsupported_verification" in r.failure_categories
                for r in domain_results
            )
        ):
            primary = verified[0]
            # Preserve format_only / unverified flags ONLY if no semantic check failed; clear auxiliary overlap flag
            clean_failures = [c for c in all_failures if c != "unverified_factual_statement"]
            return VerificationResult(
                status="VERIFIED",
                method="+".join(r.method for r in domain_results),
                scope=primary.scope,
                format_valid=True,
                semantic_verified=True,
                passed=True,
                evidence=" || ".join(r.evidence for r in verified),
                failure_categories=clean_failures,
                verification_latency_ms=lat_ms,
                uncertainty=primary.uncertainty,
                recovery_recommended=False,
                deterministic_answer=det_ans,
                details={
                    "requirement_results": req_breakdown,
                    "sub_results": [r.model_dump() for r in sub_results],
                },
            )

        primary = uncertain[0] if uncertain else domain_results[0]
        rec_flag = bool(self.policy.treat_uncertain_as_recoverable and mode == "strict")
        return VerificationResult(
            status=primary.status,
            method="+".join(r.method for r in domain_results),
            scope=primary.scope,
            format_valid=all(r.format_valid is not False for r in sub_results),
            semantic_verified=False,
            passed=None,
            evidence=" || ".join(r.evidence for r in domain_results),
            failure_categories=all_failures or ["unverified_factual_statement"],
            verification_latency_ms=lat_ms,
            uncertainty=primary.uncertainty,
            recovery_recommended=rec_flag,
            deterministic_answer=det_ans,
            details={
                "requirement_results": req_breakdown,
                "sub_results": [r.model_dump() for r in sub_results],
            },
        )
