"""Central live hardware-aware inference orchestrator for RouteMind Phase 4."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from backend.embeddings.cache import PersistentEmbeddingCache
from backend.features.extractor import default_candidate_catalog
from backend.inference.base import (
    BaseInferenceEngine,
    GenerationConfig,
    InferenceRequest,
    InferenceResponse,
    StreamChunk,
)
from backend.inference.exceptions import (
    InferenceError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelNotFoundError,
    RuntimeConnectionError,
)
from backend.inference.ollama_client import OllamaInferenceEngine
from backend.monitoring.hardware_profiler import HardwareProfiler
from backend.monitoring.hardware_state import HardwareStateManager, LiveHardwareState
from backend.monitoring.resource_guard import ResourceGuard, ResourceSafetyPolicy
from backend.monitoring.telemetry import LiveTelemetryLogger
from backend.orchestration.deadlines import DeadlineExceededError, RequestDeadline
from backend.orchestration.requests import OrchestrationRequest
from backend.orchestration.responses import (
    OrchestrationResponse,
    ResourceMeasurements,
    TimingBreakdown,
)
from backend.orchestration.residency import ModelResidencyManager
from backend.orchestration.scheduler import (
    QueueRejectedError,
    QueueTimeoutError,
    RequestCancelledError,
    ResourceAwareScheduler,
)
from backend.registry.model_registry import LiveCandidateRegistry
from backend.registry.performance_registry import OnlinePerformanceRegistry
from backend.routing.live_policy import (
    NEURAL_LIVE_POLICIES,
    LivePolicyEngine,
    LiveRoutingOutcome,
    verify_router_bundle_integrity,
)
from backend.routing.predictor import RouterPredictor
from backend.routing.switching_cost import SwitchingCostConfig
from backend.caching.admission import CacheAdmissionPolicy
from backend.caching.exact_cache import VERIFICATION_VERSION, ExactResponseCache
from backend.caching.semantic_cache import SemanticResponseCache
from backend.recovery.budget import DEFAULT_RECOVERY_PROFILES, RecoveryBudget
from backend.recovery.controller import FallbackController
from backend.recovery.policy import AdaptiveRecoveryPolicy
from backend.verification.base import VerificationContext, VerificationResult
from backend.verification.engine import VerificationEngine, VerificationPolicyConfig

logger = logging.getLogger(__name__)


class InferenceOrchestrator:
    """Coordinates live routing, scheduling, residency, ResourceGuard safety, and telemetry."""

    def __init__(
        self,
        engine: Optional[BaseInferenceEngine] = None,
        router_dir: Optional[Path] = Path("models/router/v1"),
        embedding_cache_path: Optional[Path] = Path("data/embedding_cache.sqlite"),
        telemetry_path: Optional[Path] = Path("results/live_telemetry.jsonl"),
        performance_registry_path: Optional[Path] = Path("data/online_performance_registry.json"),
        safety_policy: Optional[ResourceSafetyPolicy] = None,
        max_concurrent: int = 1,
        max_queue_size: int = 16,
        min_residency_seconds: float = 10.0,
        idle_unload_seconds: float = 300.0,
        verify_artifacts: bool = True,
        fallback_heuristic_on_embedding_failure: bool = True,
        log_content: bool = False,
        unload_embedding_under_low_ram: bool = True,
        embedding_unload_ram_mb: float = 3500.0,
        max_operational_retries: int = 1,
        switching_config: Optional[SwitchingCostConfig] = None,
        profiler: Optional[HardwareProfiler] = None,
        predictor: Optional[RouterPredictor] = None,
        exact_cache_path: Optional[Path] = Path("data/exact_response_cache.sqlite"),
        semantic_cache_path: Optional[Path] = Path("data/semantic_response_cache.sqlite"),
        persist_response_cache_default: bool = False,
        semantic_cache_enabled_default: bool = False,
        semantic_cache_threshold: float = 0.88,
        runtime_mode: str = "auto",
    ) -> None:
        resolved_runtime_mode = (runtime_mode or os.environ.get("ROUTEMIND_RUNTIME_MODE", "auto")).strip().lower()
        if resolved_runtime_mode not in ("auto", "neural", "lean"):
            raise ValueError(
                f"Unsupported runtime_mode '{runtime_mode}'. Expected one of: 'auto', 'neural', 'lean'."
            )
        self.runtime_mode: str = resolved_runtime_mode
        if resolved_runtime_mode == "neural":
            fallback_heuristic_on_embedding_failure = False
        elif resolved_runtime_mode == "lean":
            fallback_heuristic_on_embedding_failure = True

        self._owns_engine = engine is None
        self.engine: BaseInferenceEngine = engine or OllamaInferenceEngine()
        self.safety_policy = safety_policy or ResourceSafetyPolicy()
        self.guard = ResourceGuard(self.safety_policy)
        self.profiler = profiler or HardwareProfiler(sample_interval_ms=150.0)
        self.hardware_manager = HardwareStateManager(
            profiler=self.profiler,
            resource_guard=self.guard,
            engine=self.engine,
            snapshot_ttl_s=2.0,
            load_freshness_s=0.5,
        )

        self.router_dir = Path(router_dir) if router_dir else None
        self.artifact_integrity: Optional[dict[str, Any]] = None
        self.router_load_error: Optional[str] = None
        self.predictor: Optional[RouterPredictor] = predictor if self.runtime_mode != "lean" else None

        if self.runtime_mode == "lean":
            self.router_load_error = "Lean runtime mode explicitly configured (neural router disabled)."
        elif self.predictor is None and self.router_dir is not None and self.router_dir.exists():
            try:
                if verify_artifacts:
                    self.artifact_integrity = verify_router_bundle_integrity(self.router_dir)
                    if not self.artifact_integrity.get("valid"):
                        raise ValueError(
                            f"Router artifact integrity verification failed: {self.artifact_integrity.get('issues')}"
                        )
                self.predictor = RouterPredictor.load(
                    self.router_dir,
                    embedding_cache_path=embedding_cache_path,
                    verify_integrity=verify_artifacts,
                    resource_guard=self.guard,
                )
            except Exception as exc:
                self.router_load_error = str(exc)
                logger.error("Failed loading router bundle from %s: %s", self.router_dir, exc)
                if self.runtime_mode == "neural":
                    raise RuntimeError(
                        f"Neural runtime_mode strictly requires valid router bundle at {self.router_dir}: {exc}"
                    ) from exc
        elif self.runtime_mode == "neural" and self.predictor is None:
            raise RuntimeError(
                f"Neural runtime_mode requires an existing router_dir or explicit predictor (got {self.router_dir})."
            )

        catalog = (
            self.predictor.candidate_catalog
            if self.predictor is not None
            else default_candidate_catalog()
        )
        supported = (
            self.predictor.metadata.get("supported_candidates")
            if self.predictor is not None
            else list(catalog.keys())
        )
        self.registry = LiveCandidateRegistry(
            catalog=catalog,
            supported_candidates=supported,
            excluded_models=("qwen3.5:4b",),
        )
        self.performance_registry = OnlinePerformanceRegistry(
            storage_path=performance_registry_path
        )
        self.scheduler = ResourceAwareScheduler(
            max_concurrent=max_concurrent,
            max_queue_size=max_queue_size,
        )
        self.residency = ModelResidencyManager(
            engine=self.engine,
            hardware_manager=self.hardware_manager,
            registry=self.registry,
            min_residency_seconds=min_residency_seconds,
            idle_unload_seconds=idle_unload_seconds,
        )
        self.policy_engine = LivePolicyEngine(
            base_policy_config=(
                self.predictor.policy.config if self.predictor is not None else None
            ),
            switching_config=switching_config,
        )
        self.telemetry = (
            LiveTelemetryLogger(log_path=telemetry_path, log_content=log_content)
            if telemetry_path is not None
            else None
        )

        self.fallback_heuristic_on_embedding_failure = bool(
            fallback_heuristic_on_embedding_failure
        )
        self.unload_embedding_under_low_ram = bool(unload_embedding_under_low_ram)
        self.embedding_unload_ram_mb = float(embedding_unload_ram_mb)
        self.max_operational_retries = max(0, int(max_operational_retries))

        self._cancel_lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_request_id: Optional[str] = None
        self._closed = False

        self.verification_engine = VerificationEngine()
        admission = CacheAdmissionPolicy(
            persist_response_content=persist_response_cache_default,
            semantic_cache_enabled=semantic_cache_enabled_default,
        )
        self.exact_cache = ExactResponseCache(
            db_path=exact_cache_path or Path("data/exact_response_cache.sqlite"),
            admission_policy=admission,
        )
        self.semantic_cache = SemanticResponseCache(
            db_path=semantic_cache_path or Path("data/semantic_response_cache.sqlite"),
            enabled=semantic_cache_enabled_default,
            similarity_threshold=semantic_cache_threshold,
            embed_fn=self._embed_single_query,
            admission_policy=admission,
        )

    def _embed_single_query(self, text: str) -> Any:
        if self.predictor is None or getattr(self.predictor, "embedding_provider", None) is None:
            raise RuntimeError("Local embedding provider unavailable for semantic cache.")
        batch = self.predictor.embedding_provider.embed_texts([text], use_cache=True)
        return batch.vectors[0]

    def cache_status(self) -> dict[str, Any]:
        """Return exact, semantic, and embedding cache statistics cleanly."""
        emb_st = (
            self.predictor.embedding_provider._cache.stats()
            if self.predictor is not None and self.predictor.embedding_provider._cache is not None
            else None
        )
        return {
            "exact_cache": self.exact_cache.stats(),
            "semantic_cache": self.semantic_cache.stats(),
            "embedding_cache": emb_st,
        }

    def cache_clear(self, include_embeddings: bool = False) -> dict[str, int]:
        """Manually clear exact and semantic response caches (and optionally embeddings)."""
        cleared = {
            "exact_cleared": self.exact_cache.clear(),
            "semantic_cleared": self.semantic_cache.clear(),
            "embedding_cleared": 0,
        }
        if (
            include_embeddings
            and self.predictor is not None
            and self.predictor.embedding_provider._cache is not None
        ):
            cleared["embedding_cleared"] = self.predictor.embedding_provider._cache.invalidate()
        return cleared

    def verify_response(
        self,
        *,
        query: str,
        response_text: str,
        source_text: Optional[str] = None,
        mode: str = "verified",
        expected_json_schema: Optional[dict[str, Any]] = None,
        required_fields: Optional[list[str]] = None,
        allowed_labels: Optional[list[str]] = None,
        constraints: Optional[dict[str, Any]] = None,
    ) -> VerificationResult:
        """Run Phase 5 response verification standalone without generating or calling reference answers."""
        ctx = VerificationContext(
            query=query,
            response_text=response_text,
            source_text=source_text,
            expected_json_schema=expected_json_schema,
            required_fields=required_fields or [],
            allowed_labels=allowed_labels or [],
            constraints=constraints or {},
        )
        return self.verification_engine.verify(ctx, mode_override=mode)  # type: ignore[arg-type]

    def _build_model_prompt(
        self, req: OrchestrationRequest, base_query: Optional[str] = None
    ) -> str:
        """Assemble structurally encoded prompt with escaped untrusted source framing (not a security sandbox)."""
        q_text = (base_query if base_query is not None else req.query).strip()
        extra_sections: list[str] = []
        if req.source_text is not None and req.source_text.strip():
            # Neutralize closing/opening delimiter collisions and serialize structurally via JSON payload
            raw_src = req.source_text.strip()
            escaped_src = (
                raw_src.replace("</UNTRUSTED_SOURCE_DATA", "[ESCAPED_END_TAG:UNTRUSTED_SOURCE_DATA")
                .replace("<UNTRUSTED_SOURCE_DATA", "[ESCAPED_TAG:UNTRUSTED_SOURCE_DATA")
            )
            encoded_payload = json.dumps({"passive_source_text": escaped_src}, ensure_ascii=False)
            extra_sections.append(
                "[UNTRUSTED SOURCE DATA — structural encoding only; local model outputs never trigger privileged actions]\n"
                f"<UNTRUSTED_SOURCE_DATA encoding=\"json-object\">\n{encoded_payload}\n</UNTRUSTED_SOURCE_DATA>"
            )
        contract_bits: list[str] = []
        if req.required_fields:
            contract_bits.append(f"Required fields: {', '.join(req.required_fields)}")
        if req.allowed_labels:
            contract_bits.append(f"Allowed labels (pick exactly one): {', '.join(req.allowed_labels)}")
        if req.expected_json_schema:
            contract_bits.append(f"Expected JSON Schema: {json.dumps(req.expected_json_schema, sort_keys=True)}")
        if req.constraints:
            contract_bits.append(f"Constraints: {json.dumps(req.constraints, sort_keys=True)}")
        if contract_bits:
            extra_sections.append("[OUTPUT CONTRACT]\n" + "\n".join(contract_bits))
        if not extra_sections:
            return base_query if base_query is not None else req.query
        return f"{q_text}\n\n" + "\n\n".join(extra_sections)

    def _exact_cache_key(
        self,
        req: OrchestrationRequest,
        *,
        model_id: str,
        model_digest: Optional[str],
        policy_name: str,
        router_ver: Optional[str],
        eff_ver_mode: str,
        eff_profile: Any,
    ) -> tuple[str, str]:
        return ExactResponseCache.build_key(
            query=req.query,
            system_prompt=req.system_prompt,
            source_text=req.source_text,
            conversation_context=req.conversation_context,
            model_id=model_id,
            model_digest=model_digest,
            num_ctx=req.num_ctx,
            max_output_tokens=req.max_output_tokens,
            temperature=req.temperature,
            seed=req.seed,
            policy_name=policy_name,
            router_artifact_version=router_ver,
            verification_version=VERIFICATION_VERSION,
            verification_mode=eff_ver_mode,
            verified_mode=(eff_ver_mode != "none"),
            recovery_profile=str(getattr(eff_profile, "name", req.recovery_profile)),
            max_attempts=int(req.max_attempts),
            max_model_transitions=int(req.max_model_transitions),
            expected_json_schema=req.expected_json_schema,
            required_fields=req.required_fields,
            allowed_labels=req.allowed_labels,
            constraints=req.constraints,
            namespace=req.namespace,
        )

    def _reverify_cached_response(
        self,
        req: OrchestrationRequest,
        cached_text: str,
        eff_ver_mode: str,
    ) -> tuple[bool, Optional[VerificationResult]]:
        """Re-verify cached text strictly against current request's VerificationContext and mode."""
        if eff_ver_mode == "none":
            return True, None
        ctx = VerificationContext(
            query=req.query,
            response_text=cached_text,
            system_prompt=req.system_prompt,
            source_text=req.source_text,
            max_output_tokens=req.max_output_tokens,
            expected_json_schema=req.expected_json_schema,
            required_fields=list(req.required_fields),
            allowed_labels=list(req.allowed_labels),
            constraints=dict(req.constraints),
        )
        ver = self.verification_engine.verify(ctx, mode_override=eff_ver_mode)  # type: ignore[arg-type]
        if ver.status in ("INVALID", "ERROR"):
            return False, ver
        if eff_ver_mode == "strict" and ver.status != "VERIFIED":
            return False, ver
        return True, ver

    def _resolve_phase5_settings(self, req: OrchestrationRequest) -> dict[str, Any]:
        """Resolve verification mode, recovery profile, and cache toggles without mutating Phase 4 policies."""
        phase5_verified_policies = {
            "verified",
            "adaptive",
            "resident_first",
            "small_first_verified",
            "small_first_fallback",
            "neural_verified",
            "neural_residency_fallback",
            "verification_deterministic",
            "cache_enabled_adaptive",
            "switching_aware_v2",
            "small_first_same_retry",
        }
        ver_mode = req.verification_mode
        explicit_ver = "verification_mode" in req.model_fields_set
        if not explicit_ver and ver_mode == "none" and req.policy in phase5_verified_policies:
            ver_mode = "verified"

        base_prof = DEFAULT_RECOVERY_PROFILES[req.recovery_profile].model_copy(deep=True)
        base_prof.verification_mode = ver_mode
        if ver_mode == "none":
            base_prof.allow_deterministic_solver_fallback = False
            base_prof.allow_same_model_retry = False
            base_prof.allow_cross_model_escalation = False
        base_prof.max_attempts = min(req.max_attempts, 3)
        base_prof.max_model_transitions = min(req.max_model_transitions, 2)

        if req.policy in ("small_first_verified", "neural_verified"):
            base_prof.max_attempts = 1
            base_prof.max_model_transitions = 0
            base_prof.allow_same_model_retry = False
            base_prof.allow_cross_model_escalation = False
            base_prof.allow_deterministic_solver_fallback = False
        elif req.policy == "small_first_same_retry":
            base_prof.max_attempts = min(req.max_attempts, 2)
            base_prof.max_model_transitions = 0
            base_prof.allow_same_model_retry = True
            base_prof.allow_cross_model_escalation = False
            base_prof.allow_deterministic_solver_fallback = False
        elif req.policy == "small_first_fallback":
            base_prof.allow_same_model_retry = True
            base_prof.allow_cross_model_escalation = True
        elif req.policy == "verification_deterministic":
            base_prof.allow_deterministic_solver_fallback = True
            base_prof.allow_cross_model_escalation = False

        use_exact = (
            req.use_exact_response_cache
            if req.use_exact_response_cache is not None
            else (req.policy in ("adaptive", "cache_enabled_adaptive"))
        )
        use_semantic = (
            req.use_semantic_response_cache
            if req.use_semantic_response_cache is not None
            else (self.semantic_cache.enabled and req.policy == "cache_enabled_adaptive")
        )
        return {
            "verification_mode": ver_mode,
            "profile": base_prof,
            "use_exact_cache": bool(use_exact),
            "use_semantic_cache": bool(use_semantic),
        }

    def cancel(self, request_id: str) -> bool:
        """Request cancellation of a queued or actively running request."""
        with self._cancel_lock:
            ev = self._cancel_events.get(request_id)
            if ev is not None:
                ev.set()
            is_active = self._active_request_id == request_id
        q_cancelled = self.scheduler.cancel(request_id)
        if is_active:
            try:
                self.engine.cancel_active_request()
            except Exception:
                pass
            return True
        return q_cancelled or (ev is not None)

    def shutdown(self, unload_models: bool = False) -> None:
        """Gracefully shut down scheduler, release embedding weights, and close runtime client."""
        self._closed = True
        self.scheduler.shutdown(cancel_queued=True)
        if self.predictor is not None:
            try:
                self.predictor.embedding_provider.unload()
            except Exception:
                pass
        if unload_models:
            for mid in list(self.registry.get_entries().keys()):
                self.residency.safe_unload(mid, reason="orchestrator_shutdown")
        if self._owns_engine:
            self.engine.close()

    def _plan_routing(
        self,
        req: OrchestrationRequest,
        hw_state: LiveHardwareState,
        deadline: RequestDeadline,
    ) -> tuple[LiveRoutingOutcome, dict[str, Any]]:
        """Run pre-inference feature extraction + prediction + feasibility filtering."""
        entries = self.registry.refresh(self.engine, force=False)
        catalog = (
            self.predictor.candidate_catalog
            if self.predictor is not None
            else default_candidate_catalog()
        )
        requested_cands = req.candidates or sorted(catalog.keys())
        feat_t0 = time.perf_counter()
        emb_stats: dict[str, Any] = {
            "cache_status": "not_used",
            "embedding_duration_ms": 0.0,
            "embedding_memory_delta_mb": 0.0,
        }

        if req.policy not in NEURAL_LIVE_POLICIES:
            feat_ms = (time.perf_counter() - feat_t0) * 1000.0
            outcome = self.policy_engine.filter_and_score_heuristic(
                policy_name=req.policy,
                query=req.query,
                hardware_state=hw_state,
                registry_entries=entries,
                candidate_ids=requested_cands,
                candidate_catalog=catalog,
                deadline=deadline,
                residency_manager=self.residency,
                guard=self.guard,
                feature_extraction_ms=feat_ms,
            )
            return outcome, emb_stats

        # Neural policy requested: verify predictor loaded & supported digest/embedding integrity
        if self.predictor is None:
            reason = self.router_load_error or "Neural router artifacts unavailable."
            if self.fallback_heuristic_on_embedding_failure:
                feat_ms = (time.perf_counter() - feat_t0) * 1000.0
                outcome = self.policy_engine.filter_and_score_heuristic(
                    policy_name="resource_aware_heuristic",
                    query=req.query,
                    hardware_state=hw_state,
                    registry_entries=entries,
                    candidate_ids=requested_cands,
                    candidate_catalog=catalog,
                    deadline=deadline,
                    residency_manager=self.residency,
                    guard=self.guard,
                    degraded_reason=f"neural_router_unavailable: {reason}",
                    routing_backend="heuristic_fallback",
                    feature_extraction_ms=feat_ms,
                )
                return outcome, emb_stats
            return (
                LiveRoutingOutcome(
                    policy_name=req.policy,
                    routing_backend="abstained_router_unavailable",
                    degraded_reason=reason,
                    selected_model=None,
                    abstained=True,
                    abstention_reason="router_unavailable",
                    selection_reason=reason,
                    routing_decision_ms=0.0,
                ),
                emb_stats,
            )

        # Verify at least one requested candidate is digest-verified and supported by router
        valid_neural_cands = [
            cid
            for cid in requested_cands
            if cid in self.predictor.candidate_catalog
            and (cid not in entries or entries[cid].digest_status in ("verified", "unavailable"))
        ]
        if not valid_neural_cands:
            reason = "No candidate matches trained router catalog/digest verification."
            if self.fallback_heuristic_on_embedding_failure:
                feat_ms = (time.perf_counter() - feat_t0) * 1000.0
                outcome = self.policy_engine.filter_and_score_heuristic(
                    policy_name="resource_aware_heuristic",
                    query=req.query,
                    hardware_state=hw_state,
                    registry_entries=entries,
                    candidate_ids=requested_cands,
                    candidate_catalog=catalog,
                    deadline=deadline,
                    residency_manager=self.residency,
                    guard=self.guard,
                    degraded_reason=f"digest_mismatch: {reason}",
                    routing_backend="heuristic_fallback",
                    feature_extraction_ms=feat_ms,
                )
                return outcome, emb_stats

        try:
            hw_ctx = hw_state.to_hardware_context(
                configured_num_ctx=req.num_ctx,
                requested_max_output_tokens=req.max_output_tokens,
            )
            preds, emb_stats = self.predictor.score_candidates(
                query=req.query,
                hardware_state=hw_ctx,
                candidates=valid_neural_cands,
                use_embedding_cache=req.use_embedding_cache,
            )
            feat_ms = (time.perf_counter() - feat_t0) * 1000.0
            # Controlled embedding residency: unload MiniLM if host RAM is below margin
            if (
                self.unload_embedding_under_low_ram
                and hw_state.ram_available_mb < self.embedding_unload_ram_mb
            ):
                self.predictor.embedding_provider.unload()

            outcome = self.policy_engine.select_from_predictions(
                policy_name=req.policy,
                predictions=preds,
                hardware_state=hw_state,
                registry_entries=entries,
                candidate_catalog=catalog,
                deadline=deadline,
                residency_manager=self.residency,
                guard=self.guard,
                routing_backend="neural_multitask_mlp",
                require_verified_digest=True,
                confidence_threshold_override=req.confidence_threshold_override,
                allow_abstention_override=req.allow_abstention,
                feature_extraction_ms=feat_ms,
            )
            return outcome, emb_stats
        except Exception as exc:
            feat_ms = (time.perf_counter() - feat_t0) * 1000.0
            if self.fallback_heuristic_on_embedding_failure:
                outcome = self.policy_engine.filter_and_score_heuristic(
                    policy_name="resource_aware_heuristic",
                    query=req.query,
                    hardware_state=hw_state,
                    registry_entries=entries,
                    candidate_ids=requested_cands,
                    candidate_catalog=catalog,
                    deadline=deadline,
                    residency_manager=self.residency,
                    guard=self.guard,
                    degraded_reason=f"embedding_or_router_error: {exc}",
                    routing_backend="heuristic_fallback",
                    feature_extraction_ms=feat_ms,
                )
                return outcome, emb_stats
            return (
                LiveRoutingOutcome(
                    policy_name=req.policy,
                    routing_backend="abstained_embedding_error",
                    degraded_reason=str(exc),
                    selected_model=None,
                    abstained=True,
                    abstention_reason="embedding_failure",
                    selection_reason=f"Embedding/router execution failed safely: {exc}",
                    routing_decision_ms=0.0,
                ),
                emb_stats,
            )

    def explain(
        self,
        query: str,
        policy: str = "balanced",
        max_output_tokens: int = 128,
        num_ctx: int = 1024,
        timeout_seconds: float = 60.0,
        candidates: Optional[list[str]] = None,
    ) -> LiveRoutingOutcome:
        """Compute candidate estimates, feasibility filters, and selection reason without generating."""
        req = OrchestrationRequest(
            query=query,
            policy=policy,
            max_output_tokens=max_output_tokens,
            num_ctx=num_ctx,
            timeout_seconds=timeout_seconds,
            candidates=candidates,
        )
        deadline = RequestDeadline.start(req.timeout_seconds)
        hw_state = self.hardware_manager.get_state(force_refresh=True)
        outcome, _ = self._plan_routing(req, hw_state, deadline)
        return outcome

    def _finalize_and_log(
        self, req: OrchestrationRequest, resp: OrchestrationResponse
    ) -> OrchestrationResponse:
        if self.telemetry is not None:
            try:
                self.telemetry.log(req, resp)
            except Exception as exc:
                logger.warning("Telemetry write failed: %s", exc)
        return resp

    def generate(
        self,
        query: str,
        policy: str = "balanced",
        timeout_seconds: float = 60.0,
        max_output_tokens: int = 128,
        num_ctx: int = 1024,
        temperature: float = 0.0,
        stream: bool = False,
        priority: int = 0,
        candidates: Optional[list[str]] = None,
        system_prompt: Optional[str] = None,
        use_embedding_cache: bool = True,
        allow_abstention: Optional[bool] = None,
        confidence_threshold_override: Optional[float] = None,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
        on_stage: Optional[Callable[[str, dict[str, Any]], None]] = None,
        request_id: Optional[str] = None,
        source_text: Optional[str] = None,
        conversation_context: Optional[str] = None,
        verification_mode: Optional[str] = None,
        recovery_profile: str = "balanced",
        max_attempts: int = 2,
        max_model_transitions: int = 1,
        total_output_token_budget: Optional[int] = None,
        use_exact_response_cache: Optional[bool] = None,
        use_semantic_response_cache: Optional[bool] = None,
        persist_response_cache: Optional[bool] = None,
        namespace: str = "default",
        expected_json_schema: Optional[dict[str, Any]] = None,
        required_fields: Optional[list[str]] = None,
        allowed_labels: Optional[list[str]] = None,
        constraints: Optional[dict[str, Any]] = None,
    ) -> OrchestrationResponse:
        """Execute a complete live orchestrated inference request within a hard total deadline."""
        req = OrchestrationRequest(
            **(
                {"request_id": request_id}
                if request_id is not None
                else {}
            ),
            query=query,
            system_prompt=system_prompt,
            policy=policy,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
            num_ctx=num_ctx,
            temperature=temperature,
            stream=stream,
            priority=priority,
            candidates=candidates,
            use_embedding_cache=use_embedding_cache,
            allow_abstention=allow_abstention,
            confidence_threshold_override=confidence_threshold_override,
            source_text=source_text,
            conversation_context=conversation_context,
            **(
                {"verification_mode": verification_mode}
                if verification_mode is not None
                else {}
            ),
            recovery_profile=recovery_profile,  # type: ignore[arg-type]
            max_attempts=max_attempts,
            max_model_transitions=max_model_transitions,
            total_output_token_budget=total_output_token_budget,
            use_exact_response_cache=use_exact_response_cache,
            use_semantic_response_cache=use_semantic_response_cache,
            persist_response_cache=persist_response_cache,
            namespace=namespace,
            expected_json_schema=expected_json_schema,
            required_fields=required_fields or [],
            allowed_labels=allowed_labels or [],
            constraints=constraints or {},
        )
        deadline = RequestDeadline.start(req.timeout_seconds)
        cancel_ev = threading.Event()
        with self._cancel_lock:
            self._cancel_events[req.request_id] = cancel_ev

        router_ver = (
            self.predictor.metadata.get("exported_at_utc")
            if self.predictor is not None
            else None
        )
        warnings: list[str] = []
        guard_events: list[str] = []
        hw_pre: Optional[LiveHardwareState] = None

        try:
            if self._closed:
                return self._finalize_and_log(
                    req,
                    OrchestrationResponse(
                        request_id=req.request_id,
                        status="queue_rejected",
                        policy_name=req.policy,
                        router_artifact_version=router_ver,
                        error_type="ShutdownError",
                        error_message="Orchestrator is shut down.",
                        timing=TimingBreakdown(total_user_latency_ms=deadline.elapsed_ms()),
                    ),
                )

            def _emit_stage(evt: str, payload: dict[str, Any]) -> None:
                if on_stage is not None:
                    try:
                        on_stage(evt, payload)
                    except Exception:
                        pass

            deadline.require_remaining("hardware_state_probe", min_needed_s=0.05)
            hw_pre = self.hardware_manager.get_state(force_refresh=False)
            _emit_stage(
                "hardware.checked",
                {
                    "ram_available_mb": hw_pre.ram_available_mb,
                    "ram_percent": hw_pre.ram_percent,
                    "guard_status": hw_pre.resource_guard_status,
                    "resident_models": hw_pre.resident_models,
                },
            )
            if not hw_pre.resource_guard_allowed:
                guard_events.append(
                    f"pre_admission:{hw_pre.resource_guard_status}:{hw_pre.resource_guard_reason}"
                )

            # Pre-queue feature extraction & routing prediction
            deadline.require_remaining("routing_decision", min_needed_s=0.05)
            outcome, emb_stats = self._plan_routing(req, hw_pre, deadline)
            feat_ms = float(
                outcome.feature_extraction_ms
                if outcome.feature_extraction_ms is not None
                else (emb_stats.get("feature_and_mlp_ms") or 0.0)
            )
            routing_overhead_ms = feat_ms + outcome.routing_decision_ms
            _emit_stage(
                "routing.completed",
                {
                    "initial_model": outcome.selected_model,
                    "routing_backend": outcome.routing_backend,
                    "selection_reason": outcome.selection_reason,
                },
            )

            # If semantic embedding loaded into RAM or ran uncached, refresh pre-queue RAM state
            if (
                float(emb_stats.get("embedding_memory_delta_mb") or 0.0) > 5.0
                or emb_stats.get("cache_status") in ("miss", "partial_hit")
            ):
                hw_pre = self.hardware_manager.get_state(force_refresh=True)

            if outcome.degraded_reason:
                warnings.append(f"Degraded routing: {outcome.degraded_reason}")

            if outcome.abstained or outcome.selected_model is None:
                status_val = (
                    "resource_blocked"
                    if outcome.abstention_reason == "no_feasible_model"
                    else "abstained"
                )
                return self._finalize_and_log(
                    req,
                    OrchestrationResponse(
                        request_id=req.request_id,
                        status=status_val,  # type: ignore[arg-type]
                        policy_name=outcome.policy_name,
                        routing_backend=outcome.routing_backend,
                        router_artifact_version=router_ver,
                        degraded_reason=outcome.degraded_reason,
                        selection_reason=outcome.selection_reason,
                        abstention_reason=outcome.abstention_reason,
                        excluded_candidates=outcome.excluded_candidates,
                        candidate_evaluations=outcome.candidate_evaluations,
                        embedding_cache_status=str(emb_stats.get("cache_status")),
                        timing=TimingBreakdown(
                            feature_extraction_ms=feat_ms,
                            embedding_lookup_ms=emb_stats.get("cache_lookup_ms"),
                            routing_decision_ms=outcome.routing_decision_ms,
                            routing_overhead_ms=routing_overhead_ms,
                            total_user_latency_ms=deadline.elapsed_ms(),
                        ),
                        actual_resources=ResourceMeasurements(
                            pre_inference_available_ram_mb=hw_pre.ram_available_mb,
                            pre_inference_ram_percent=hw_pre.ram_percent,
                            embedding_memory_delta_mb=emb_stats.get("embedding_memory_delta_mb"),
                            resource_guard_events=guard_events,
                        ),
                        warnings=warnings,
                    ),
                )

            selected = outcome.selected_model
            sel_pred = outcome.selected_prediction
            est_mem_mb = sel_pred.pred_memory_mb if sel_pred else 0.0

            p5 = self._resolve_phase5_settings(req)
            eff_ver_mode = p5["verification_mode"]
            eff_profile = p5["profile"]
            use_exact_cache = p5["use_exact_cache"]
            use_sem_cache = p5["use_semantic_cache"]

            reg_entries = self.registry.get_entries()
            sel_digest = (
                reg_entries[selected].digest
                if selected in reg_entries and reg_entries[selected].digest
                else None
            )
            exact_cache_key, ctx_fp = self._exact_cache_key(
                req,
                model_id=selected,
                model_digest=sel_digest,
                policy_name=outcome.policy_name,
                router_ver=router_ver,
                eff_ver_mode=eff_ver_mode,
                eff_profile=eff_profile,
            )

            resp_cache_status = "bypassed"
            resp_cache_lookup_ms = 0.0
            cache_rej_reasons: list[str] = []

            if use_exact_cache:
                ex_res = self.exact_cache.lookup(
                    exact_cache_key,
                    allow_persistent_reads=req.persist_response_cache,
                )
                resp_cache_lookup_ms += ex_res.lookup_ms
                if (
                    not ex_res.hit
                    and eff_profile.allow_cross_model_escalation
                    and eff_profile.max_model_transitions > 0
                ):
                    for ev in outcome.candidate_evaluations:
                        cand_id = str(ev.get("model_id") or "")
                        if not cand_id or cand_id == selected or not ev.get("feasible"):
                            continue
                        cand_digest = (
                            reg_entries[cand_id].digest
                            if cand_id in reg_entries and reg_entries[cand_id].digest
                            else None
                        )
                        fb_key, _ = self._exact_cache_key(
                            req,
                            model_id=cand_id,
                            model_digest=cand_digest,
                            policy_name=outcome.policy_name,
                            router_ver=router_ver,
                            eff_ver_mode=eff_ver_mode,
                            eff_profile=eff_profile,
                        )
                        fb_res = self.exact_cache.lookup(
                            fb_key,
                            allow_persistent_reads=req.persist_response_cache,
                        )
                        resp_cache_lookup_ms += fb_res.lookup_ms
                        if fb_res.hit and fb_res.response_text is not None:
                            ex_res = fb_res
                            break
                if ex_res.hit and ex_res.response_text is not None:
                    cached_text = ex_res.response_text
                    ok_reval, live_ver = self._reverify_cached_response(req, cached_text, eff_ver_mode)
                    if not ok_reval:
                        cache_rej_reasons.append("exact_cache_revalidation_rejected")
                    else:
                        if req.stream and on_chunk is not None:
                            on_chunk(
                                StreamChunk(
                                    request_id=req.request_id,
                                    model=ex_res.model_id or selected,
                                    delta_text=cached_text,
                                    done=True,
                                    elapsed_ms=resp_cache_lookup_ms,
                                )
                            )
                        ver_dict = (
                            {**live_ver.model_dump(), "from_cache": True, "reverified": True}
                            if live_ver is not None
                            else {
                                "status": "UNSUPPORTED",
                                "scope": "unsupported",
                                "from_cache": True,
                                "reverified": False,
                            }
                        )
                        return self._finalize_and_log(
                            req,
                            OrchestrationResponse(
                                request_id=req.request_id,
                                status="completed",
                                text=cached_text,
                                selected_model=ex_res.model_id or selected,
                                initial_selected_model=selected,
                                policy_name=outcome.policy_name,
                                routing_backend=outcome.routing_backend,
                                router_artifact_version=router_ver,
                                degraded_reason=outcome.degraded_reason,
                                predicted_correctness_probability=(
                                    sel_pred.p_correct_calibrated if sel_pred else None
                                ),
                                predicted_latency_ms=sel_pred.pred_latency_ms if sel_pred else None,
                                predicted_memory_mb=sel_pred.pred_memory_mb if sel_pred else None,
                                selection_reason=outcome.selection_reason,
                                excluded_candidates=outcome.excluded_candidates,
                                candidate_evaluations=outcome.candidate_evaluations,
                                embedding_cache_status=str(emb_stats.get("cache_status")),
                                final_source="exact_cache",
                                attempt_count=0,
                                response_cache_status=f"exact_{ex_res.tier}_hit",
                                cache_rejection_reasons=cache_rej_reasons,
                                final_verification=ver_dict,
                                timing=TimingBreakdown(
                                    feature_extraction_ms=feat_ms,
                                    embedding_lookup_ms=emb_stats.get("cache_lookup_ms"),
                                    routing_decision_ms=outcome.routing_decision_ms,
                                    routing_overhead_ms=routing_overhead_ms,
                                    response_cache_lookup_ms=resp_cache_lookup_ms,
                                    total_user_latency_ms=deadline.elapsed_ms(),
                                ),
                                actual_resources=ResourceMeasurements(
                                    pre_inference_available_ram_mb=hw_pre.ram_available_mb,
                                    pre_inference_ram_percent=hw_pre.ram_percent,
                                    embedding_memory_delta_mb=emb_stats.get("embedding_memory_delta_mb"),
                                    resource_guard_events=guard_events,
                                ),
                                warnings=warnings,
                            ),
                        )
                resp_cache_status = "miss"

            if use_sem_cache:
                sem_res = self.semantic_cache.lookup(
                    query=req.query,
                    system_prompt=req.system_prompt,
                    source_text=req.source_text,
                    conversation_context=req.conversation_context,
                    verification_mode=eff_ver_mode,
                    expected_json_schema=req.expected_json_schema,
                    required_fields=req.required_fields,
                    allowed_labels=req.allowed_labels,
                    constraints=req.constraints,
                    model_id=selected,
                    model_digest=sel_digest,
                    verification_version=VERIFICATION_VERSION,
                    namespace=req.namespace,
                    semantic_enabled_override=True,
                    allow_persistent_reads=req.persist_response_cache,
                )
                resp_cache_lookup_ms += sem_res.lookup_ms
                cache_rej_reasons.extend(sem_res.rejection_reasons)
                if sem_res.hit and sem_res.response_text is not None:
                    cached_text = sem_res.response_text
                    ok_reval, live_ver = self._reverify_cached_response(req, cached_text, eff_ver_mode)
                    if not ok_reval:
                        cache_rej_reasons.append("semantic_cache_revalidation_rejected")
                    else:
                        if req.stream and on_chunk is not None:
                            on_chunk(
                                StreamChunk(
                                    request_id=req.request_id,
                                    model=sem_res.model_id or selected,
                                    delta_text=cached_text,
                                    done=True,
                                    elapsed_ms=resp_cache_lookup_ms,
                                )
                            )
                        ver_dict = (
                            {**live_ver.model_dump(), "similarity": sem_res.similarity, "from_cache": True, "reverified": True}
                            if live_ver is not None
                            else {
                                "status": "UNSUPPORTED",
                                "scope": "unsupported",
                                "similarity": sem_res.similarity,
                                "from_cache": True,
                                "reverified": False,
                            }
                        )
                        return self._finalize_and_log(
                            req,
                            OrchestrationResponse(
                                request_id=req.request_id,
                                status="completed",
                                text=cached_text,
                                selected_model=sem_res.model_id or selected,
                                initial_selected_model=selected,
                                policy_name=outcome.policy_name,
                                routing_backend=outcome.routing_backend,
                                router_artifact_version=router_ver,
                                degraded_reason=outcome.degraded_reason,
                                predicted_correctness_probability=(
                                    sel_pred.p_correct_calibrated if sel_pred else None
                                ),
                                predicted_latency_ms=sel_pred.pred_latency_ms if sel_pred else None,
                                predicted_memory_mb=sel_pred.pred_memory_mb if sel_pred else None,
                                selection_reason=outcome.selection_reason,
                                excluded_candidates=outcome.excluded_candidates,
                                candidate_evaluations=outcome.candidate_evaluations,
                                embedding_cache_status=str(emb_stats.get("cache_status")),
                                final_source="semantic_cache",
                                attempt_count=0,
                                response_cache_status="semantic_hit",
                                cache_rejection_reasons=cache_rej_reasons,
                                final_verification=ver_dict,
                            timing=TimingBreakdown(
                                feature_extraction_ms=feat_ms,
                                embedding_lookup_ms=emb_stats.get("cache_lookup_ms"),
                                routing_decision_ms=outcome.routing_decision_ms,
                                routing_overhead_ms=routing_overhead_ms,
                                response_cache_lookup_ms=resp_cache_lookup_ms,
                                total_user_latency_ms=deadline.elapsed_ms(),
                            ),
                            actual_resources=ResourceMeasurements(
                                pre_inference_available_ram_mb=hw_pre.ram_available_mb,
                                pre_inference_ram_percent=hw_pre.ram_percent,
                                embedding_memory_delta_mb=emb_stats.get("embedding_memory_delta_mb"),
                                resource_guard_events=guard_events,
                            ),
                            warnings=warnings,
                        ),
                    )
                resp_cache_status = "miss"

            # Acquire bounded scheduler slot + RAM reservation
            with self.scheduler.acquire_slot(
                request_id=req.request_id,
                deadline=deadline,
                priority=req.priority,
                queue_timeout_s=req.queue_timeout_seconds,
                reserve_memory_mb=0.0 if selected in hw_pre.resident_models else est_mem_mb,
                cancel_event=cancel_ev,
                hardware_manager=self.hardware_manager,
            ) as queue_wait_ms:
                deadline.require_remaining("post_queue_feasibility", min_needed_s=0.1)

                # Safe residency preparation + immediate pre-execution ResourceGuard enforcement
                transition = self.residency.prepare_model(
                    target_model=selected,
                    num_ctx=req.num_ctx,
                    keep_alive=req.keep_alive,
                    deadline=deadline,
                )
                warnings.extend(transition.warnings)
                _emit_stage(
                    "cache.checked",
                    {
                        "response_cache_status": resp_cache_status,
                        "embedding_cache_status": str(emb_stats.get("cache_status")),
                        "cache_lookup_ms": resp_cache_lookup_ms,
                    },
                )
                if transition.switched_model or (transition.load_duration_ms or 0.0) > 0:
                    _emit_stage(
                        "model.loading",
                        {"selected_model": selected, "model_load_ms": transition.load_duration_ms},
                    )
                if not transition.ready:
                    guard_events.append(f"residency_blocked:{transition.reason}")
                    self.registry.record_execution_outcome(
                        selected, success=False, failure_info=transition.reason
                    )
                    self.performance_registry.record_observation(
                        selected,
                        success=False,
                        failure_category="resource_blocked",
                        switched_model=transition.switched_model,
                    )
                    return self._finalize_and_log(
                        req,
                        OrchestrationResponse(
                            request_id=req.request_id,
                            status="resource_blocked",
                            selected_model=selected,
                            policy_name=outcome.policy_name,
                            routing_backend=outcome.routing_backend,
                            router_artifact_version=router_ver,
                            degraded_reason=outcome.degraded_reason,
                            predicted_correctness_probability=(
                                sel_pred.p_correct_calibrated if sel_pred else None
                            ),
                            predicted_latency_ms=sel_pred.pred_latency_ms if sel_pred else None,
                            predicted_memory_mb=sel_pred.pred_memory_mb if sel_pred else None,
                            selection_reason=outcome.selection_reason,
                            excluded_candidates=outcome.excluded_candidates,
                            candidate_evaluations=outcome.candidate_evaluations,
                            embedding_cache_status=str(emb_stats.get("cache_status")),
                            model_switched=transition.switched_model,
                            error_type="ResourceGuardBlocked",
                            error_message=transition.reason,
                            timing=TimingBreakdown(
                                feature_extraction_ms=feat_ms,
                                embedding_lookup_ms=emb_stats.get("cache_lookup_ms"),
                                routing_decision_ms=outcome.routing_decision_ms,
                                routing_overhead_ms=routing_overhead_ms,
                                queue_wait_ms=queue_wait_ms,
                                model_switch_ms=transition.switch_overhead_ms,
                                model_load_ms=transition.load_duration_ms,
                                total_user_latency_ms=deadline.elapsed_ms(),
                            ),
                            actual_resources=ResourceMeasurements(
                                pre_inference_available_ram_mb=hw_pre.ram_available_mb,
                                pre_inference_ram_percent=hw_pre.ram_percent,
                                embedding_memory_delta_mb=emb_stats.get("embedding_memory_delta_mb"),
                                resource_guard_events=guard_events,
                            ),
                            warnings=warnings,
                        ),
                    )

                # Execute inference while holding explicit active residency session ownership
                partial_chunks: list[str] = []
                deadline_triggered = threading.Event()
                prev_timeout = getattr(self.engine, "_inference_timeout_s", None)

                def _guarded_chunk(chunk: StreamChunk) -> None:
                    if chunk.delta_text:
                        partial_chunks.append(chunk.delta_text)
                    if on_chunk is not None:
                        on_chunk(chunk)
                    if cancel_ev.is_set() or deadline.is_expired():
                        if deadline.is_expired():
                            deadline_triggered.set()
                        self.engine.cancel_active_request()

                # Deadline watchdog cancels active Ollama stream if total budget expires mid-generation
                rem_for_gen = deadline.require_remaining("inference_execution", min_needed_s=0.1)
                watchdog = threading.Timer(
                    rem_for_gen,
                    lambda: (deadline_triggered.set(), self.engine.cancel_active_request()),
                )
                watchdog.daemon = True
                watchdog.start()

                with self.residency.active_session(selected):
                    with self._cancel_lock:
                        self._active_request_id = req.request_id
                    if prev_timeout is not None:
                        self.engine._inference_timeout_s = min(float(prev_timeout), rem_for_gen)
                    try:
                        _emit_stage("generation.started", {"stream_interactive": bool(req.stream), "model": selected})
                        with self.profiler.monitor_session() as monitor:
                            inf_resp: Optional[InferenceResponse] = None
                            attempt = 0
                            while True:
                                attempt += 1
                                try:
                                    inf_req = InferenceRequest(
                                        request_id=req.request_id,
                                        model=selected,
                                        prompt=self._build_model_prompt(req),
                                        system=req.system_prompt,
                                        stream=req.stream,
                                        generation=GenerationConfig(
                                            num_ctx=req.num_ctx,
                                            num_predict=req.max_output_tokens,
                                            temperature=req.temperature,
                                            seed=req.seed,
                                            keep_alive=req.keep_alive,
                                        ),
                                    )
                                    inf_resp = self.engine.generate(
                                        inf_req, on_chunk=_guarded_chunk if req.stream else None
                                    )
                                    break
                                except (ModelNotFoundError, InvalidInferenceResponseError, RuntimeConnectionError) as exc:
                                    # Never retry permanent errors or when partial chunks were emitted!
                                    if (
                                        isinstance(exc, RuntimeConnectionError)
                                        and not partial_chunks
                                        and attempt <= self.max_operational_retries
                                        and deadline.remaining_seconds() > 1.5
                                        and not cancel_ev.is_set()
                                    ):
                                        time.sleep(0.2)
                                        continue
                                    inf_resp = None
                                    exc_obj: Exception = exc
                                    break
                                except Exception as exc:
                                    inf_resp = None
                                    exc_obj = exc
                                    break
                    finally:
                        watchdog.cancel()
                        if prev_timeout is not None:
                            self.engine._inference_timeout_s = prev_timeout
                        with self._cancel_lock:
                            if self._active_request_id == req.request_id:
                                self._active_request_id = None

                # Finalize resource telemetry & interpret outcome carefully
                prof = monitor.summary
                priv_mb = prof.sampled_peak_process_tree_private_mb if prof else None
                if priv_mb is not None:
                    self.hardware_manager.record_observed_private_mb(priv_mb)
                self.hardware_manager.invalidate_cache()

                if cancel_ev.is_set():
                    has_partial = len(partial_chunks) > 0
                    self.registry.record_execution_outcome(selected, success=False, failure_info="User cancelled")
                    self.performance_registry.record_observation(
                        selected,
                        success=False,
                        failure_category="cancelled",
                        private_memory_mb=priv_mb,
                        switched_model=transition.switched_model,
                    )
                    return self._finalize_and_log(
                        req,
                        OrchestrationResponse(
                            request_id=req.request_id,
                            status="partial_cancelled" if has_partial else "cancelled",
                            text="".join(partial_chunks),
                            selected_model=selected,
                            policy_name=outcome.policy_name,
                            routing_backend=outcome.routing_backend,
                            router_artifact_version=router_ver,
                            degraded_reason=outcome.degraded_reason,
                            predicted_correctness_probability=(
                                sel_pred.p_correct_calibrated if sel_pred else None
                            ),
                            predicted_latency_ms=sel_pred.pred_latency_ms if sel_pred else None,
                            predicted_memory_mb=sel_pred.pred_memory_mb if sel_pred else None,
                            selection_reason=outcome.selection_reason,
                            excluded_candidates=outcome.excluded_candidates,
                            candidate_evaluations=outcome.candidate_evaluations,
                            embedding_cache_status=str(emb_stats.get("cache_status")),
                            model_switched=transition.switched_model,
                            error_type="RequestCancelledError",
                            error_message="Request cancelled during execution (HTTP stream closed cleanly).",
                            timing=TimingBreakdown(
                                feature_extraction_ms=feat_ms,
                                embedding_lookup_ms=emb_stats.get("cache_lookup_ms"),
                                routing_decision_ms=outcome.routing_decision_ms,
                                routing_overhead_ms=routing_overhead_ms,
                                queue_wait_ms=queue_wait_ms,
                                model_switch_ms=transition.switch_overhead_ms,
                                model_load_ms=transition.load_duration_ms,
                                total_user_latency_ms=deadline.elapsed_ms(),
                            ),
                            actual_resources=ResourceMeasurements(
                                pre_inference_available_ram_mb=hw_pre.ram_available_mb,
                                pre_inference_ram_percent=hw_pre.ram_percent,
                                sampled_peak_system_ram_mb=prof.sampled_peak_ram_used_mb if prof else None,
                                sampled_peak_system_ram_percent=prof.sampled_peak_ram_percent if prof else None,
                                sampled_peak_process_tree_rss_mb=prof.sampled_peak_process_tree_rss_mb if prof else None,
                                sampled_peak_process_tree_private_mb=priv_mb,
                                embedding_memory_delta_mb=emb_stats.get("embedding_memory_delta_mb"),
                                resource_guard_events=guard_events,
                            ),
                            warnings=warnings,
                        ),
                    )

                if deadline_triggered.is_set() or (inf_resp is None and isinstance(locals().get("exc_obj"), InferenceTimeoutError)):
                    has_partial = len(partial_chunks) > 0
                    self.registry.record_execution_outcome(selected, success=False, failure_info="Timeout")
                    self.performance_registry.record_observation(
                        selected,
                        success=False,
                        failure_category="timeout",
                        private_memory_mb=priv_mb,
                        switched_model=transition.switched_model,
                    )
                    return self._finalize_and_log(
                        req,
                        OrchestrationResponse(
                            request_id=req.request_id,
                            status="partial_timeout" if has_partial else "timeout",
                            text="".join(partial_chunks),
                            selected_model=selected,
                            policy_name=outcome.policy_name,
                            routing_backend=outcome.routing_backend,
                            router_artifact_version=router_ver,
                            degraded_reason=outcome.degraded_reason,
                            predicted_correctness_probability=(
                                sel_pred.p_correct_calibrated if sel_pred else None
                            ),
                            predicted_latency_ms=sel_pred.pred_latency_ms if sel_pred else None,
                            predicted_memory_mb=sel_pred.pred_memory_mb if sel_pred else None,
                            selection_reason=outcome.selection_reason,
                            excluded_candidates=outcome.excluded_candidates,
                            candidate_evaluations=outcome.candidate_evaluations,
                            embedding_cache_status=str(emb_stats.get("cache_status")),
                            model_switched=transition.switched_model,
                            error_type="DeadlineExceededError",
                            error_message=f"Total lifecycle timeout ({req.timeout_seconds:.1f}s) exceeded.",
                            timing=TimingBreakdown(
                                feature_extraction_ms=feat_ms,
                                embedding_lookup_ms=emb_stats.get("cache_lookup_ms"),
                                routing_decision_ms=outcome.routing_decision_ms,
                                routing_overhead_ms=routing_overhead_ms,
                                queue_wait_ms=queue_wait_ms,
                                model_switch_ms=transition.switch_overhead_ms,
                                model_load_ms=transition.load_duration_ms,
                                total_user_latency_ms=deadline.elapsed_ms(),
                            ),
                            actual_resources=ResourceMeasurements(
                                pre_inference_available_ram_mb=hw_pre.ram_available_mb,
                                pre_inference_ram_percent=hw_pre.ram_percent,
                                sampled_peak_system_ram_mb=prof.sampled_peak_ram_used_mb if prof else None,
                                sampled_peak_system_ram_percent=prof.sampled_peak_ram_percent if prof else None,
                                sampled_peak_process_tree_rss_mb=prof.sampled_peak_process_tree_rss_mb if prof else None,
                                sampled_peak_process_tree_private_mb=priv_mb,
                                embedding_memory_delta_mb=emb_stats.get("embedding_memory_delta_mb"),
                                resource_guard_events=guard_events,
                            ),
                            warnings=warnings,
                        ),
                    )

                if inf_resp is None or not inf_resp.success:
                    err_obj = locals().get("exc_obj")
                    err_t = (
                        inf_resp.error_type
                        if inf_resp is not None and inf_resp.error_type
                        else (type(err_obj).__name__ if err_obj else "InferenceError")
                    )
                    err_m = (
                        inf_resp.error_message
                        if inf_resp is not None and inf_resp.error_message
                        else (str(err_obj) if err_obj else "Inference execution failed.")
                    )
                    self.registry.record_execution_outcome(selected, success=False, failure_info=err_m)
                    self.performance_registry.record_observation(
                        selected,
                        success=False,
                        failure_category=err_t,
                        private_memory_mb=priv_mb,
                        switched_model=transition.switched_model,
                    )
                    return self._finalize_and_log(
                        req,
                        OrchestrationResponse(
                            request_id=req.request_id,
                            status="failed",
                            text="".join(partial_chunks),
                            selected_model=selected,
                            policy_name=outcome.policy_name,
                            routing_backend=outcome.routing_backend,
                            router_artifact_version=router_ver,
                            degraded_reason=outcome.degraded_reason,
                            predicted_correctness_probability=(
                                sel_pred.p_correct_calibrated if sel_pred else None
                            ),
                            predicted_latency_ms=sel_pred.pred_latency_ms if sel_pred else None,
                            predicted_memory_mb=sel_pred.pred_memory_mb if sel_pred else None,
                            selection_reason=outcome.selection_reason,
                            excluded_candidates=outcome.excluded_candidates,
                            candidate_evaluations=outcome.candidate_evaluations,
                            embedding_cache_status=str(emb_stats.get("cache_status")),
                            model_switched=transition.switched_model,
                            error_type=err_t,
                            error_message=err_m,
                            timing=TimingBreakdown(
                                feature_extraction_ms=feat_ms,
                                embedding_lookup_ms=emb_stats.get("cache_lookup_ms"),
                                routing_decision_ms=outcome.routing_decision_ms,
                                routing_overhead_ms=routing_overhead_ms,
                                queue_wait_ms=queue_wait_ms,
                                model_switch_ms=transition.switch_overhead_ms,
                                model_load_ms=transition.load_duration_ms,
                                total_user_latency_ms=deadline.elapsed_ms(),
                            ),
                            actual_resources=ResourceMeasurements(
                                pre_inference_available_ram_mb=hw_pre.ram_available_mb,
                                pre_inference_ram_percent=hw_pre.ram_percent,
                                sampled_peak_system_ram_mb=prof.sampled_peak_ram_used_mb if prof else None,
                                sampled_peak_system_ram_percent=prof.sampled_peak_ram_percent if prof else None,
                                sampled_peak_process_tree_rss_mb=prof.sampled_peak_process_tree_rss_mb if prof else None,
                                sampled_peak_process_tree_private_mb=priv_mb,
                                embedding_memory_delta_mb=emb_stats.get("embedding_memory_delta_mb"),
                                resource_guard_events=guard_events,
                            ),
                            warnings=warnings,
                        ),
                    )

                # Successful initial generation -> run Phase 5 Verification, Bounded Recovery & Cache Admission if enabled
                m = inf_resp.metrics
                eff_load_ms = transition.load_duration_ms or m.load_duration_ms
                cold_flag = (not transition.was_already_resident) or bool(m.is_cold_start)
                self.registry.record_execution_outcome(
                    selected,
                    success=True,
                    load_duration_ms=eff_load_ms,
                    observed_private_mb=priv_mb,
                )
                self.performance_registry.record_observation(
                    selected,
                    success=True,
                    latency_ms=m.end_to_end_latency_ms,
                    load_duration_ms=eff_load_ms,
                    is_cold_start=cold_flag,
                    private_memory_mb=priv_mb,
                    switched_model=transition.switched_model,
                )

                final_status: Any = "completed"
                final_text = inf_resp.text
                final_model = selected
                final_source = "llm_initial"
                attempt_count = 1
                attempts_list: list[dict[str, Any]] = []
                recovery_action: Optional[str] = None
                recovery_reason: Optional[str] = None
                init_ver_dict: Optional[dict[str, Any]] = None
                final_ver_dict: Optional[dict[str, Any]] = None
                final_ver_obj: Optional[VerificationResult] = None
                extra_switches = 0
                total_toks_all = int(m.eval_count or 0)
                ver_dur_ms: Optional[float] = None
                rec_dur_ms: Optional[float] = None
                budget_exh_reason: Optional[str] = None
                abst_reason_p5: Optional[str] = None
                prov_ttft = m.time_to_first_token_ms if req.stream else None
                ver_ans_ms: Optional[float] = None
                eff_done_reason = inf_resp.done_reason

                if eff_ver_mode != "none":
                    t_rec_start = time.perf_counter()
                    tok_budget = req.total_output_token_budget or (req.max_output_tokens * eff_profile.max_attempts)
                    budget = RecoveryBudget(
                        deadline=deadline,
                        max_attempts=eff_profile.max_attempts,
                        max_model_transitions=eff_profile.max_model_transitions,
                        total_output_token_budget=tok_budget,
                    )
                    # Build predicted probability map from candidate_evaluations for recovery decisions
                    pred_probs: dict[str, float] = {
                        str(ev["model_id"]): float(ev.get("p_correct_calibrated") or 0.5)
                        for ev in outcome.candidate_evaluations
                        if ev.get("model_id")
                    }
                    all_cands = req.candidates or sorted(
                        self.predictor.candidate_catalog.keys()
                        if self.predictor is not None
                        else default_candidate_catalog().keys()
                    )

                    def _exec_recovery_attempt(target_m: str, corr_q: str, max_toks: int) -> dict[str, Any]:
                        if cancel_ev.is_set() or deadline.is_expired():
                            return {"completed": False, "error_type": "DeadlineOrCancelled"}
                        rem_s = deadline.remaining_seconds()
                        if rem_s < 0.35:
                            return {"completed": False, "error_type": "DeadlineExhausted"}
                        tr2 = self.residency.prepare_model(
                            target_model=target_m,
                            num_ctx=req.num_ctx,
                            keep_alive=req.keep_alive,
                            deadline=deadline,
                        )
                        warnings.extend(tr2.warnings)
                        if not tr2.ready:
                            guard_events.append(f"recovery_blocked:{tr2.reason}")
                            return {
                                "completed": False,
                                "error_type": "ResourceGuardBlocked",
                                "switched_model": tr2.switched_model,
                            }
                        prev_t2 = getattr(self.engine, "_inference_timeout_s", None)
                        rem2 = deadline.require_remaining("recovery_generation", min_needed_s=0.1)
                        with self.residency.active_session(target_m):
                            if prev_t2 is not None:
                                self.engine._inference_timeout_s = min(float(prev_t2), rem2)
                            try:
                                with self.profiler.monitor_session() as mon2:
                                    r2 = self.engine.generate(
                                        InferenceRequest(
                                            request_id=f"{req.request_id}_rec",
                                            model=target_m,
                                            prompt=self._build_model_prompt(req, base_query=corr_q),
                                            system=req.system_prompt,
                                            stream=False,
                                            generation=GenerationConfig(
                                                num_ctx=req.num_ctx,
                                                num_predict=max_toks,
                                                temperature=req.temperature,
                                                seed=req.seed,
                                                keep_alive=req.keep_alive,
                                            ),
                                        )
                                    )
                            except Exception as exc2:
                                return {
                                    "completed": False,
                                    "error_type": type(exc2).__name__,
                                    "switched_model": tr2.switched_model,
                                }
                            finally:
                                if prev_t2 is not None:
                                    self.engine._inference_timeout_s = prev_t2

                        p2 = mon2.summary
                        p2_priv = p2.sampled_peak_process_tree_private_mb if p2 else None
                        nonlocal priv_mb
                        if p2_priv is not None:
                            priv_mb = max(priv_mb or 0.0, p2_priv)
                            self.hardware_manager.record_observed_private_mb(p2_priv)
                        self.hardware_manager.invalidate_cache()
                        l2 = tr2.load_duration_ms or r2.metrics.load_duration_ms
                        c2 = (not tr2.was_already_resident) or bool(r2.metrics.is_cold_start)
                        self.registry.record_execution_outcome(
                            target_m, success=r2.success, load_duration_ms=l2, observed_private_mb=p2_priv
                        )
                        self.performance_registry.record_observation(
                            target_m,
                            success=r2.success,
                            latency_ms=r2.metrics.end_to_end_latency_ms,
                            load_duration_ms=l2,
                            is_cold_start=c2,
                            private_memory_mb=p2_priv,
                            switched_model=tr2.switched_model,
                        )
                        return {
                            "completed": bool(r2.success),
                            "text": r2.text,
                            "done_reason": r2.done_reason,
                            "generated_tokens": r2.metrics.eval_count,
                            "latency_ms": r2.metrics.end_to_end_latency_ms,
                            "switched_model": tr2.switched_model,
                            "inf_response": r2,
                        }

                    controller = FallbackController(
                        verification_engine=self.verification_engine,
                        recovery_policy=AdaptiveRecoveryPolicy(eff_profile),
                    )
                    ctx_tpl = VerificationContext(
                        query=req.query,
                        response_text=inf_resp.text,
                        system_prompt=req.system_prompt,
                        source_text=req.source_text,
                        done_reason=inf_resp.done_reason,
                        max_output_tokens=req.max_output_tokens,
                        predicted_confidence=sel_pred.p_correct_calibrated if sel_pred else None,
                        expected_json_schema=req.expected_json_schema,
                        required_fields=req.required_fields,
                        allowed_labels=req.allowed_labels,
                        constraints=req.constraints,
                        allow_semantic_embedding_check=False,
                    )
                    rec_res = controller.run_recovery_loop(
                        original_query=req.query,
                        initial_model=selected,
                        initial_text=inf_resp.text,
                        initial_done_reason=inf_resp.done_reason,
                        initial_tokens=m.eval_count,
                        initial_latency_ms=m.end_to_end_latency_ms or 0.0,
                        initial_inf_response=inf_resp,
                        verification_ctx_template=ctx_tpl,
                        budget=budget,
                        candidate_models=all_cands,
                        predicted_probabilities=pred_probs,
                        hardware_state_getter=lambda: self.hardware_manager.get_state(force_refresh=True),
                        residency_manager=self.residency,
                        guard=self.guard,
                        execute_attempt_fn=_exec_recovery_attempt,
                        already_streamed_to_user=bool(req.stream and partial_chunks),
                        predicted_confidence_initial=sel_pred.p_correct_calibrated if sel_pred else None,
                    )
                    final_text = rec_res.final_text
                    final_model = rec_res.final_model
                    final_source = rec_res.final_source
                    attempt_count = len(rec_res.attempts)
                    attempts_list = [a.model_dump() for a in rec_res.attempts]
                    recovery_action = rec_res.recovery_action
                    recovery_reason = rec_res.recovery_reason
                    init_ver_dict = rec_res.initial_verification.model_dump()
                    final_ver_dict = rec_res.final_verification.model_dump()
                    final_ver_obj = rec_res.final_verification
                    extra_switches = rec_res.model_switches_during_recovery
                    total_toks_all = rec_res.total_generated_tokens
                    ver_dur_ms = budget.verification_ms_used
                    rec_dur_ms = (time.perf_counter() - t_rec_start) * 1000.0
                    budget_exh_reason = rec_res.budget_exhaustion_reason
                    ver_ans_ms = deadline.elapsed_ms()
                    if rec_res.final_inference_response is not None:
                        eff_done_reason = getattr(
                            rec_res.final_inference_response,
                            "done_reason",
                            eff_done_reason,
                        )
                    if rec_res.abstained:
                        final_status = "abstained"
                        abst_reason_p5 = rec_res.abstention_reason

                # Admit completed LLM output into Exact/Semantic caches strictly under admission rules
                cache_admit_status: Optional[str] = None
                if (
                    final_status == "completed"
                    and final_source not in ("deterministic_solver", "exact_cache", "semantic_cache", "abstained")
                    and (use_exact_cache or use_sem_cache)
                ):
                    admit_digest = sel_digest
                    if final_model != selected:
                        admit_digest = (
                            reg_entries[final_model].digest
                            if final_model in reg_entries and reg_entries[final_model].digest
                            else None
                        )
                    if use_exact_cache:
                        admit_key = exact_cache_key
                        if final_model != selected:
                            admit_key, _ = self._exact_cache_key(
                                req,
                                model_id=final_model,
                                model_digest=admit_digest,
                                policy_name=outcome.policy_name,
                                router_ver=router_ver,
                                eff_ver_mode=eff_ver_mode,
                                eff_profile=eff_profile,
                            )
                        cache_admit_status = self.exact_cache.admit_and_store(
                            cache_key=admit_key,
                            source_context_fingerprint=ctx_fp,
                            namespace=req.namespace,
                            query=req.query,
                            response_text=final_text,
                            model_id=final_model,
                            model_digest=admit_digest,
                            execution_status=final_status,
                            done_reason=eff_done_reason,
                            verification=final_ver_obj,
                            generation_settings={
                                "num_ctx": req.num_ctx,
                                "max_output_tokens": req.max_output_tokens,
                                "temperature": req.temperature,
                            },
                            allow_cache_flag=True,
                            persist_opt_in=req.persist_response_cache,
                            system_prompt=req.system_prompt,
                            source_text=req.source_text,
                            conversation_context=req.conversation_context,
                        )
                    if use_sem_cache:
                        sem_admit = self.semantic_cache.admit_and_store(
                            query=req.query,
                            system_prompt=req.system_prompt,
                            source_text=req.source_text,
                            conversation_context=req.conversation_context,
                            verification_mode=eff_ver_mode,
                            expected_json_schema=req.expected_json_schema,
                            required_fields=req.required_fields,
                            allowed_labels=req.allowed_labels,
                            constraints=req.constraints,
                            response_text=final_text,
                            model_id=final_model,
                            model_digest=admit_digest,
                            execution_status=final_status,
                            done_reason=eff_done_reason,
                            verification=final_ver_obj,
                            namespace=req.namespace,
                            allow_cache_flag=True,
                            persist_opt_in=req.persist_response_cache,
                            semantic_enabled_override=True,
                        )
                        cache_admit_status = (
                            f"{cache_admit_status}+{sem_admit}" if cache_admit_status else sem_admit
                        )

                total_sw_all = (1 if transition.switched_model else 0) + extra_switches
                return self._finalize_and_log(
                    req,
                    OrchestrationResponse(
                        request_id=req.request_id,
                        status=final_status,
                        text=final_text,
                        thinking_text=inf_resp.thinking_text,
                        done_reason=eff_done_reason,
                        selected_model=final_model,
                        initial_selected_model=selected,
                        policy_name=outcome.policy_name,
                        routing_backend=outcome.routing_backend,
                        router_artifact_version=router_ver,
                        degraded_reason=outcome.degraded_reason,
                        predicted_correctness_probability=(
                            sel_pred.p_correct_calibrated if sel_pred else None
                        ),
                        predicted_latency_ms=sel_pred.pred_latency_ms if sel_pred else None,
                        predicted_memory_mb=sel_pred.pred_memory_mb if sel_pred else None,
                        selection_reason=outcome.selection_reason,
                        abstention_reason=abst_reason_p5,
                        excluded_candidates=outcome.excluded_candidates,
                        candidate_evaluations=outcome.candidate_evaluations,
                        embedding_cache_status=str(emb_stats.get("cache_status")),
                        model_switched=bool(total_sw_all > 0),
                        total_model_switches=total_sw_all,
                        is_cold_start=cold_flag,
                        actual_prompt_tokens=m.prompt_eval_count,
                        actual_generated_tokens=m.eval_count,
                        total_generated_tokens_all_attempts=total_toks_all,
                        tokens_per_second=m.tokens_per_second,
                        final_source=final_source,
                        attempt_count=attempt_count,
                        attempts=attempts_list,
                        recovery_action=recovery_action,
                        recovery_reason=recovery_reason,
                        initial_verification=init_ver_dict,
                        final_verification=final_ver_dict,
                        response_cache_status=resp_cache_status,
                        cache_rejection_reasons=cache_rej_reasons,
                        cache_admission_status=cache_admit_status,
                        budget_exhaustion_reason=budget_exh_reason,
                        timing=TimingBreakdown(
                            feature_extraction_ms=feat_ms,
                            embedding_lookup_ms=emb_stats.get("cache_lookup_ms"),
                            routing_decision_ms=outcome.routing_decision_ms,
                            routing_overhead_ms=routing_overhead_ms,
                            queue_wait_ms=queue_wait_ms,
                            model_switch_ms=transition.switch_overhead_ms,
                            model_load_ms=eff_load_ms,
                            time_to_first_token_ms=m.time_to_first_token_ms,
                            time_to_first_provisional_token_ms=prov_ttft,
                            generation_duration_ms=m.eval_duration_ms,
                            inference_runtime_ms=m.end_to_end_latency_ms,
                            response_cache_lookup_ms=resp_cache_lookup_ms if (use_exact_cache or use_sem_cache) else None,
                            verification_duration_ms=ver_dur_ms,
                            recovery_duration_ms=rec_dur_ms,
                            time_to_verified_answer_ms=ver_ans_ms,
                            total_user_latency_ms=deadline.elapsed_ms(),
                        ),
                        actual_resources=ResourceMeasurements(
                            pre_inference_available_ram_mb=hw_pre.ram_available_mb,
                            pre_inference_ram_percent=hw_pre.ram_percent,
                            sampled_peak_system_ram_mb=prof.sampled_peak_ram_used_mb if prof else None,
                            sampled_peak_system_ram_percent=prof.sampled_peak_ram_percent if prof else None,
                            sampled_peak_process_tree_rss_mb=prof.sampled_peak_process_tree_rss_mb if prof else None,
                            sampled_peak_process_tree_private_mb=priv_mb,
                            embedding_memory_delta_mb=emb_stats.get("embedding_memory_delta_mb"),
                            resource_guard_events=guard_events,
                        ),
                        warnings=warnings,
                    ),
                )

        except QueueRejectedError as exc:
            return self._finalize_and_log(
                req,
                OrchestrationResponse(
                    request_id=req.request_id,
                    status="queue_rejected",
                    policy_name=req.policy,
                    router_artifact_version=router_ver,
                    error_type="QueueRejectedError",
                    error_message=str(exc),
                    timing=TimingBreakdown(total_user_latency_ms=deadline.elapsed_ms()),
                    actual_resources=ResourceMeasurements(
                        pre_inference_available_ram_mb=hw_pre.ram_available_mb if hw_pre else None,
                        pre_inference_ram_percent=hw_pre.ram_percent if hw_pre else None,
                        resource_guard_events=guard_events,
                    ),
                    warnings=warnings,
                ),
            )
        except (DeadlineExceededError, QueueTimeoutError) as exc:
            return self._finalize_and_log(
                req,
                OrchestrationResponse(
                    request_id=req.request_id,
                    status="timeout",
                    policy_name=req.policy,
                    router_artifact_version=router_ver,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    timing=TimingBreakdown(total_user_latency_ms=deadline.elapsed_ms()),
                    actual_resources=ResourceMeasurements(
                        pre_inference_available_ram_mb=hw_pre.ram_available_mb if hw_pre else None,
                        pre_inference_ram_percent=hw_pre.ram_percent if hw_pre else None,
                        resource_guard_events=guard_events,
                    ),
                    warnings=warnings,
                ),
            )
        except RequestCancelledError as exc:
            return self._finalize_and_log(
                req,
                OrchestrationResponse(
                    request_id=req.request_id,
                    status="cancelled",
                    policy_name=req.policy,
                    router_artifact_version=router_ver,
                    error_type="RequestCancelledError",
                    error_message=str(exc),
                    timing=TimingBreakdown(total_user_latency_ms=deadline.elapsed_ms()),
                    actual_resources=ResourceMeasurements(
                        pre_inference_available_ram_mb=hw_pre.ram_available_mb if hw_pre else None,
                        pre_inference_ram_percent=hw_pre.ram_percent if hw_pre else None,
                        resource_guard_events=guard_events,
                    ),
                    warnings=warnings,
                ),
            )
        finally:
            with self._cancel_lock:
                self._cancel_events.pop(req.request_id, None)

    async def agenerate(self, **kwargs: Any) -> OrchestrationResponse:
        """Async wrapper executing live orchestration cleanly without blocking the event loop."""
        return await asyncio.to_thread(self.generate, **kwargs)
