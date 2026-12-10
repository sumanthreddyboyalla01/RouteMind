"""System health, hardware monitor, scheduler status, and policy catalog routes."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.api.dependencies import get_orchestrator
from backend.api.middleware import is_allowed_local_origin
from backend.orchestration.orchestrator import InferenceOrchestrator
from backend.orchestration.requests import VALID_LIVE_POLICIES

router = APIRouter(tags=["system"])

_POLICY_METADATA: dict[str, dict[str, str]] = {
    "switching_aware": {"group": "neural_phase4", "description": "Neural multi-task selection penalized by cold model-switching latency and hysteresis."},
    "balanced": {"group": "neural_phase4", "description": "Neural quality minus latency and memory penalties (Phase 3 frozen baseline)."},
    "quality_first": {"group": "neural_phase4", "description": "Prioritizes highest predicted correctness probability within ResourceGuard bounds."},
    "latency_first": {"group": "neural_phase4", "description": "Prioritizes lowest predicted latency among confident feasible candidates."},
    "memory_first": {"group": "neural_phase4", "description": "Prioritizes lowest predicted process-tree private memory within ResourceGuard."},
    "confidence_abstention": {"group": "neural_phase4", "description": "Abstains when calibrated predicted correctness falls below confidence threshold."},
    "always_0.5b": {"group": "static_baseline", "description": "Always targets qwen2.5:0.5b (strong memory and latency baseline)."},
    "always_1.5b": {"group": "static_baseline", "description": "Always targets qwen2.5:1.5b (high-accuracy static baseline)."},
    "query_length_heuristic": {"group": "heuristic_baseline", "description": "Routes short queries (<160 chars) to 0.5B and longer queries to 1.5B."},
    "resource_aware_heuristic": {"group": "heuristic_baseline", "description": "Rule-based candidate choice guided by live free RAM headroom."},
    "adaptive": {"group": "adaptive_phase5", "description": "Phase 5 default adaptive engine: switching-aware routing + verification + bounded fallback + exact caching."},
    "verified": {"group": "adaptive_phase5", "description": "Neural switching-aware selection with post-generation verification enabled."},
    "small_first_fallback": {"group": "adaptive_phase5", "description": "Starts with qwen2.5:0.5b + verification + bounded retry/escalation."},
    "small_first_verified": {"group": "adaptive_phase5", "description": "Runs qwen2.5:0.5b + deterministic verification without fallback."},
    "neural_residency_fallback": {"group": "adaptive_phase5", "description": "Neural switching-aware routing + verification + residency-aware bounded escalation."},
    "neural_verified": {"group": "adaptive_phase5", "description": "Neural balanced routing + deterministic verification without fallback."},
    "resident_first": {"group": "adaptive_phase5", "description": "Reuses already loaded candidate model with verification."},
    "verification_deterministic": {"group": "adaptive_phase5", "description": "Small-first + deterministic AST solver fallback on supported arithmetic tasks."},
    "cache_enabled_adaptive": {"group": "adaptive_phase5", "description": "Adaptive execution with exact caching (and validated semantic cache when explicitly opted in)."},
    "switching_aware_v2": {"group": "adaptive_phase7", "description": "Margin-gated residency-aware neural selection preventing cold collapse to 1.5B + bounded recovery."},
    "small_first_same_retry": {"group": "adaptive_phase7", "description": "Starts with qwen2.5:0.5b + verification + strict same-model corrective retry (zero switches)."},
}


@router.get("/auth/session")
def api_auth_session(request: Request) -> dict[str, Any]:
    """Issue same-origin local session token strictly for local browser UI & trusted local tooling."""
    sec_fetch = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch == "cross-site":
        raise HTTPException(status_code=403, detail="Cross-site session token requests are forbidden.")
    origin = request.headers.get("origin")
    host = (request.headers.get("host") or "").strip().lower()
    if origin is not None and not is_allowed_local_origin(origin, host):
        raise HTTPException(status_code=403, detail="Disallowed Origin for local session token.")
    token = str(getattr(request.app.state, "local_admin_token", "") or "")
    return {"token": token, "header": "X-RouteMind-Token", "scope": "single_local_user_session"}


@router.get("/health")
def api_health(request: Request, orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    ollama_ok = False
    ollama_ver: str | None = None
    try:
        ollama_ok = bool(orch.engine.health_check())
        if ollama_ok:
            ollama_ver = orch.engine.get_runtime_version()
    except Exception:
        ollama_ok = False

    started = float(getattr(request.app.state, "started_at_monotonic", time.monotonic()))
    return {
        "status": "ok" if ollama_ok else "degraded_ollama_offline",
        "ollama_reachable": ollama_ok,
        "ollama_version": ollama_ver,
        "router_loaded": orch.predictor is not None,
        "runtime_mode": getattr(orch, "runtime_mode", "auto"),
        "routing_backend_default": (
            "neural_multitask_mlp"
            if orch.predictor is not None
            else ("lean_heuristic" if getattr(orch, "runtime_mode", "auto") == "lean" else "heuristic_fallback")
        ),
        "router_artifact_version": (
            orch.predictor.metadata.get("exported_at_utc") if orch.predictor is not None else None
        ),
        "artifact_integrity_valid": (
            bool(orch.artifact_integrity.get("valid")) if orch.artifact_integrity else None
        ),
        "uptime_seconds": round(max(0.0, time.monotonic() - started), 2),
    }


@router.get("/status")
def api_status(orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    hw = orch.hardware_manager.get_state(force_refresh=True)
    sched = orch.scheduler.stats()
    ollama_ok = False
    try:
        ollama_ok = bool(orch.engine.health_check())
    except Exception:
        pass
    return {
        "ollama_reachable": ollama_ok,
        "hardware": hw.model_dump(exclude={"raw_snapshot"}),
        "scheduler": sched,
        "cache": orch.cache_status(),
        "artifact_integrity": orch.artifact_integrity,
        "safety_policy": orch.safety_policy.model_dump(),
    }


@router.get("/hardware")
def api_hardware(request: Request, orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    hw = orch.hardware_manager.get_state(force_refresh=True)
    raw = hw.raw_snapshot
    point = {
        "timestamp_utc": hw.captured_at_utc,
        "cpu_percent": hw.cpu_percent,
        "ram_total_mb": hw.ram_total_mb,
        "ram_available_mb": hw.ram_available_mb,
        "ram_used_mb": hw.ram_used_mb,
        "ram_percent": hw.ram_percent,
        "ollama_server_rss_mb": raw.ollama_server_rss_mb,
        "ollama_runner_rss_mb": raw.ollama_runner_rss_mb,
        "process_tree_rss_mb": raw.process_tree_rss_mb,
        "process_tree_private_mb": raw.process_tree_private_mb,
        "resident_models": hw.resident_models,
        "active_requests": hw.concurrent_inference_requests,
        "queue_depth": hw.current_queue_depth,
        "resource_guard_status": hw.resource_guard_status,
        "resource_guard_allowed": hw.resource_guard_allowed,
    }
    hist = getattr(request.app.state, "hardware_history", None)
    lock = getattr(request.app.state, "history_lock", None)
    history_list: list[dict[str, Any]] = []
    if hist is not None and lock is not None:
        with lock:
            hist.append(point)
            history_list = list(hist)

    return {
        "current": {
            **point,
            "cpu_physical_cores": hw.cpu_physical_cores,
            "cpu_logical_cores": hw.cpu_logical_cores,
            "gpu_available": hw.gpu_available,
            "gpu_memory_status": "Unavailable" if not hw.gpu_available or hw.gpu_vram_free_mb is None else f"{hw.gpu_vram_free_mb:.1f} / {hw.gpu_vram_total_mb:.1f} MB",
            "gpu_vram_total_mb": hw.gpu_vram_total_mb,
            "gpu_vram_free_mb": hw.gpu_vram_free_mb,
            "gpu_acceleration_info": "Unavailable (CPU-only host)" if not hw.gpu_available else hw.gpu_acceleration_info,
            "resource_guard_reason": hw.resource_guard_reason,
            "recent_observed_private_mb": hw.recent_observed_private_mb,
            "snapshot_age_seconds": hw.age_seconds,
            "thresholds": orch.safety_policy.model_dump(),
        },
        "history": history_list,
    }


@router.get("/policies")
def api_policies() -> dict[str, Any]:
    return {
        "policies": [
            {
                "id": pid,
                "group": _POLICY_METADATA.get(pid, {}).get("group", "other"),
                "description": _POLICY_METADATA.get(pid, {}).get("description", ""),
            }
            for pid in sorted(VALID_LIVE_POLICIES)
        ]
    }
