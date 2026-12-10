"""Inference generation, authentic SSE lifecycle streaming, explanation, cancellation, and comparison routes."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.api.dependencies import get_orchestrator
from backend.api.schemas import ComparePoliciesRequest, ExplainRequest, GenerateRequest, validate_safe_identifier
from backend.inference.base import StreamChunk
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.orchestration.requests import OrchestrationRequest

router = APIRouter(prefix="/inference", tags=["inference"])


def _sse_frame(event_type: str, data: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _ensure_ollama_or_503(orch: InferenceOrchestrator) -> None:
    try:
        if not orch.engine.health_check():
            raise HTTPException(
                status_code=503,
                detail="Local Ollama runtime is offline on 127.0.0.1:11434. Live inference is unavailable.",
            )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Failed to connect to local Ollama runtime on 127.0.0.1:11434.",
        )


@router.post("/explain")
def api_explain(
    body: ExplainRequest,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    outcome = orch.explain(
        query=body.query,
        policy=body.policy,
        max_output_tokens=body.max_output_tokens,
        num_ctx=body.num_ctx,
        timeout_seconds=body.timeout_seconds,
    )
    entries = orch.registry.get_entries()
    enriched = []
    for ev in outcome.candidate_evaluations:
        mid = str(ev.get("model_id", ""))
        e = entries.get(mid)
        enriched.append(
            {
                **ev,
                "parameter_count": e.parameter_count if e else None,
                "quantization_format": e.quantization_format if e else None,
                "available": e.available if e else None,
                "loaded": e.loaded if e else None,
            }
        )
    data = outcome.model_dump()
    data["candidate_evaluations"] = enriched
    data["estimates_only_disclaimer"] = (
        "Predicted correctness probabilities, latency, and RAM estimates are pre-inference "
        "model predictions and do not guarantee response correctness."
    )
    return data


@router.post("/generate")
async def api_generate(
    body: GenerateRequest,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    _ensure_ollama_or_503(orch)
    req_id = f"req_{uuid.uuid4().hex[:12]}"
    resp = await orch.agenerate(
        request_id=req_id,
        query=body.query,
        policy=body.policy,
        timeout_seconds=body.timeout_seconds,
        max_output_tokens=body.max_output_tokens,
        num_ctx=body.num_ctx,
        temperature=body.temperature,
        stream=False,
        verification_mode=body.verification_mode,
        recovery_profile=body.recovery_profile,
        max_attempts=body.max_attempts,
        max_model_transitions=body.max_model_transitions,
        use_exact_response_cache=body.use_exact_response_cache,
        use_semantic_response_cache=body.use_semantic_response_cache,
        persist_response_cache=body.persist_response_cache,
        namespace=body.namespace,
        source_text=body.source_text,
        system_prompt=body.system_prompt,
        required_fields=body.required_fields,
        allowed_labels=body.allowed_labels,
        expected_json_schema=body.expected_json_schema,
        constraints=body.constraints,
    )
    if resp.status == "queue_rejected":
        raise HTTPException(status_code=429, detail=resp.error_message or "Scheduler rejected request.")
    return resp.model_dump()


@router.post("/stream")
async def api_stream(
    body: GenerateRequest,
    request: Request,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> StreamingResponse:
    """Authentic Server-Sent Events lifecycle stream supporting verified-buffered and interactive modes."""
    _ensure_ollama_or_503(orch)
    req_id = f"req_{uuid.uuid4().hex[:12]}"
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=512)
    worker_done = asyncio.Event()
    terminal_event: list[tuple[str, dict[str, Any]]] = []
    dropped_intermediate_events = 0

    def _safe_enqueue(item: tuple[str, dict[str, Any]]) -> None:
        nonlocal dropped_intermediate_events
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            # Drop excess intermediate deltas gracefully under slow reader; terminal event reports exact count
            dropped_intermediate_events += 1

    def _finish_stream(term_evt: tuple[str, dict[str, Any]]) -> None:
        evt_name, payload = term_evt
        if not terminal_event:
            terminal_event.append((evt_name, {**payload, "dropped_intermediate_events": dropped_intermediate_events}))
        worker_done.set()

    def _emit(evt: str, payload: dict[str, Any]) -> None:
        if not loop.is_closed():
            loop.call_soon_threadsafe(_safe_enqueue, (evt, {"request_id": req_id, **payload}))

    def _emit_terminal(evt: str, payload: dict[str, Any]) -> None:
        if not loop.is_closed():
            loop.call_soon_threadsafe(_finish_stream, (evt, {"request_id": req_id, **payload}))

    def _on_chunk(ch: StreamChunk) -> None:
        if not body.verified_mode and ch.delta_text:
            _emit(
                "generation.token",
                {"delta": ch.delta_text, "elapsed_ms": getattr(ch, "elapsed_ms", None)},
            )

    def _on_stage(evt: str, payload: dict[str, Any]) -> None:
        _emit(evt, payload)

    def _run_sync() -> None:
        emitted_stages: set[str] = set()
        term_sent = False

        def _track_stage(evt: str, payload: dict[str, Any]) -> None:
            emitted_stages.add(evt)
            _on_stage(evt, payload)

        try:
            _emit(
                "request.accepted",
                {
                    "policy": body.policy,
                    "verified_mode": body.verified_mode,
                    "recovery_profile": body.recovery_profile,
                },
            )
            resp = orch.generate(
                request_id=req_id,
                query=body.query,
                policy=body.policy,
                timeout_seconds=body.timeout_seconds,
                max_output_tokens=body.max_output_tokens,
                num_ctx=body.num_ctx,
                temperature=body.temperature,
                # Interactive mode streams real tokens; verified mode buffers for recovery safety
                stream=(not body.verified_mode),
                verification_mode=body.verification_mode,
                recovery_profile=body.recovery_profile,
                max_attempts=body.max_attempts,
                max_model_transitions=body.max_model_transitions,
                use_exact_response_cache=body.use_exact_response_cache,
                use_semantic_response_cache=body.use_semantic_response_cache,
                persist_response_cache=body.persist_response_cache,
                namespace=body.namespace,
                source_text=body.source_text,
                system_prompt=body.system_prompt,
                required_fields=body.required_fields,
                allowed_labels=body.allowed_labels,
                expected_json_schema=body.expected_json_schema,
                constraints=body.constraints,
                on_chunk=_on_chunk if not body.verified_mode else None,
                on_stage=_track_stage,
            )

            # Fallback emission only if short-circuited on exact/semantic cache hit before scheduler slot
            if "cache.checked" not in emitted_stages:
                _emit(
                    "cache.checked",
                    {
                        "response_cache_status": resp.response_cache_status,
                        "embedding_cache_status": resp.embedding_cache_status,
                        "cache_lookup_ms": resp.timing.response_cache_lookup_ms,
                    },
                )
            if "routing.completed" not in emitted_stages:
                _emit(
                    "routing.completed",
                    {
                        "initial_model": resp.initial_selected_model or resp.selected_model,
                        "final_model": resp.selected_model,
                        "routing_backend": resp.routing_backend,
                        "selection_reason": resp.selection_reason,
                    },
                )
            if resp.initial_verification is not None:
                _emit("verification.completed", resp.initial_verification)
            if resp.attempt_count > 1:
                _emit(
                    "recovery.completed",
                    {
                        "attempts": resp.attempts,
                        "recovery_action": resp.recovery_action,
                        "final_source": resp.final_source,
                    },
                )

            if resp.status in ("cancelled", "partial_cancelled"):
                _emit_terminal("request.cancelled", resp.model_dump())
            elif resp.status in ("failed", "timeout", "partial_timeout", "resource_blocked", "queue_rejected"):
                _emit_terminal("request.failed", resp.model_dump())
            else:
                _emit_terminal("request.completed", resp.model_dump())
            term_sent = True
        except Exception as exc:
            _emit_terminal(
                "request.failed",
                {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": f"Inference stream failed safely ({type(exc).__name__}). Check local server logs.",
                },
            )
            term_sent = True
        finally:
            if not term_sent:
                _emit_terminal(
                    "request.failed",
                    {
                        "status": "failed",
                        "error_type": "StreamAborted",
                        "error_message": "Inference stream terminated cleanly.",
                    },
                )

    worker_task = asyncio.create_task(asyncio.to_thread(_run_sync))

    async def _event_gen() -> AsyncIterator[str]:
        try:
            while True:
                if await request.is_disconnected():
                    orch.cancel(req_id)
                    break
                while not queue.empty():
                    evt_name, payload = queue.get_nowait()
                    yield _sse_frame(evt_name, payload)
                if worker_done.is_set() and queue.empty():
                    if terminal_event:
                        evt_name, payload = terminal_event[0]
                        yield _sse_frame(evt_name, payload)
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.25)
                    evt_name, payload = item
                    yield _sse_frame(evt_name, payload)
                except asyncio.TimeoutError:
                    continue
        finally:
            if not worker_task.done():
                orch.cancel(req_id)
                try:
                    await worker_task
                except Exception:
                    pass

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/cancel/{request_id}")
def api_cancel(
    request_id: str,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    safe_id = validate_safe_identifier(request_id, "request_id")
    signaled = orch.cancel(safe_id)
    return {
        "request_id": safe_id,
        "cancellation_signaled": bool(signaled),
        "note": (
            "Cancellation signal delivered to scheduler/client stream; check request telemetry "
            "or terminal SSE event to verify whether Ollama runner halted mid-evaluation."
        ),
    }


@router.post("/compare")
async def api_compare_policies(
    body: ComparePoliciesRequest,
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    """Bounded sequential comparison across <=4 policies on a single user prompt."""
    _ensure_ollama_or_503(orch)
    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for pol in body.policies:
        resp = await orch.agenerate(
            query=body.query,
            policy=pol,
            timeout_seconds=body.timeout_seconds,
            max_output_tokens=body.max_output_tokens,
            verification_mode=body.verification_mode,
            use_exact_response_cache=body.use_exact_response_cache,
            use_semantic_response_cache=False,
            source_text=body.source_text,
            namespace=f"compare_{pol}",
        )
        results.append(
            {
                "policy": pol,
                "status": resp.status,
                "text": resp.text,
                "initial_model": resp.initial_selected_model or resp.selected_model,
                "final_model": resp.selected_model,
                "final_source": resp.final_source,
                "verification_status": (resp.final_verification or {}).get("status"),
                "verification_scope": (resp.final_verification or {}).get("scope"),
                "total_user_latency_ms": resp.timing.total_user_latency_ms,
                "model_load_ms": resp.timing.model_load_ms,
                "model_switch_ms": resp.timing.model_switch_ms,
                "sampled_peak_private_ram_mb": resp.actual_resources.sampled_peak_process_tree_private_mb,
                "response_cache_status": resp.response_cache_status,
                "attempt_count": resp.attempt_count,
                "total_model_switches": resp.total_model_switches,
                "error_message": resp.error_message,
            }
        )

    return {
        "comparison_scope": "exploratory_single_query_sequential",
        "elapsed_total_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
        "cache_note": (
            "Response cache disabled across compared policies"
            if not body.use_exact_response_cache
            else "Exact response cache enabled per isolated policy namespace"
        ),
        "disclaimer": (
            "Single-query exploratory comparison; do not infer general benchmark accuracy on open-ended prompts."
        ),
        "results": results,
    }
