"""Live request telemetry analytics, pagination, filtering, and sanitized export routes."""

from __future__ import annotations

import csv
import io
import json
import statistics
from collections import Counter, deque
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from backend.api.dependencies import get_orchestrator
from backend.monitoring.telemetry import sanitize_telemetry_structure
from backend.orchestration.orchestrator import InferenceOrchestrator
from benchmarks.reporting import compute_percentile

router = APIRouter(prefix="/analytics", tags=["analytics"])

_SENSITIVE_FIELDS = frozenset({"opt_in_query_text", "opt_in_response_text"})
_MAX_ANALYTICS_RECORDS = 10_000


def _csv_safe_cell(val: Any) -> Any:
    """Prevent spreadsheet formula injection in exported CSV cells cleanly."""
    if val is None or isinstance(val, (int, float, bool)):
        return val
    s = str(val)
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _load_sanitized_records(telemetry_path: Optional[Path], limit: int = _MAX_ANALYTICS_RECORDS) -> list[dict[str, Any]]:
    if telemetry_path is None or not telemetry_path.exists():
        return []
    ring: deque[dict[str, Any]] = deque(maxlen=max(1, int(limit)))
    try:
        with telemetry_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    for k in _SENSITIVE_FIELDS:
                        obj.pop(k, None)
                    ring.append(sanitize_telemetry_structure(obj))
                except Exception:
                    continue
    except OSError:
        return []
    return list(ring)


def _filter_records(
    records: list[dict[str, Any]],
    model: Optional[str] = None,
    policy: Optional[str] = None,
    status: Optional[str] = None,
    verification_status: Optional[str] = None,
    cache_status: Optional[str] = None,
    since_minutes: Optional[int] = None,
) -> list[dict[str, Any]]:
    filtered = records
    if model:
        filtered = [r for r in filtered if (r.get("final_selected_model") or r.get("selected_candidate")) == model]
    if policy:
        filtered = [r for r in filtered if r.get("policy_name") == policy]
    if status:
        filtered = [r for r in filtered if r.get("outcome_status") == status]
    if verification_status:
        filtered = [
            r
            for r in filtered
            if ((r.get("final_verification") or {}).get("status") or "NONE") == verification_status
        ]
    if cache_status:
        filtered = [
            r
            for r in filtered
            if (r.get("response_cache_status") or r.get("embedding_cache_status") or "bypassed") == cache_status
        ]
    if since_minutes is not None and since_minutes > 0:
        from datetime import datetime, timedelta, timezone
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=since_minutes)
        kept = []
        for r in filtered:
            ts = r.get("timestamp_utc")
            if not ts:
                continue
            try:
                dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                if dt >= cutoff:
                    kept.append(r)
            except Exception:
                continue
        filtered = kept
    return filtered


def _compute_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "empty": True,
            "sample_count": 0,
            "completed_count": 0,
            "completion_rate": None,
            "error_rate": None,
            "mean_latency_ms": None,
            "median_latency_ms": None,
            "p95_latency_ms": None,
            "mean_private_ram_mb": None,
            "peak_private_ram_mb": None,
            "model_switch_count": 0,
            "recovery_activation_rate": None,
            "exact_cache_hit_rate": None,
            "status_distribution": {},
            "model_distribution": {},
            "verification_distribution": {},
            "cache_distribution": {},
            "attempts_distribution": {},
            "note": "No live requests recorded yet in telemetry; execute a query or inspect recorded benchmarks.",
        }

    completed = [r for r in records if r.get("outcome_status") == "completed"]
    errors = [r for r in records if r.get("outcome_status") in ("failed", "timeout", "partial_timeout", "resource_blocked", "queue_rejected")]
    lats = [float(r["total_user_latency_ms"]) for r in completed if r.get("total_user_latency_ms") is not None]
    rams = [float(r["sampled_peak_process_tree_private_mb"]) for r in records if r.get("sampled_peak_process_tree_private_mb") is not None]
    feat_ms = [float(r["feature_extraction_ms"]) for r in records if r.get("feature_extraction_ms") is not None]
    load_ms = [float(r["model_load_ms"]) for r in records if r.get("model_load_ms") is not None]
    q_ms = [float(r["queue_wait_ms"]) for r in records if r.get("queue_wait_ms") is not None]

    models = Counter((r.get("final_selected_model") or r.get("selected_candidate") or "none") for r in records)
    statuses = Counter(r.get("outcome_status") or "unknown" for r in records)
    ver_sts = Counter(((r.get("final_verification") or {}).get("status") or "NONE") for r in records)
    cache_sts = Counter(r.get("response_cache_status") or "bypassed" for r in records)
    att_dist = Counter(str(r.get("attempt_count") or 1) for r in records)
    switches = sum(int(r.get("total_model_switches") or 0) for r in records)
    rec_acts = sum(1 for r in records if (r.get("attempt_count") or 1) > 1 or r.get("final_source") == "deterministic_solver")
    exact_hits = sum(1 for r in records if r.get("final_source") == "exact_cache")

    return {
        "empty": False,
        "sample_count": total,
        "completed_count": len(completed),
        "completion_rate": len(completed) / total,
        "error_rate": len(errors) / total,
        "mean_latency_ms": statistics.mean(lats) if lats else None,
        "median_latency_ms": statistics.median(lats) if lats else None,
        "p95_latency_ms": compute_percentile(lats, 95.0) if lats else None,
        "mean_feature_overhead_ms": statistics.mean(feat_ms) if feat_ms else None,
        "mean_model_load_ms": statistics.mean(load_ms) if load_ms else None,
        "mean_queue_wait_ms": statistics.mean(q_ms) if q_ms else None,
        "mean_private_ram_mb": statistics.mean(rams) if rams else None,
        "peak_private_ram_mb": max(rams) if rams else None,
        "model_switch_count": switches,
        "recovery_activation_rate": rec_acts / total,
        "exact_cache_hit_rate": exact_hits / total,
        "status_distribution": dict(statuses),
        "model_distribution": dict(models),
        "verification_distribution": dict(ver_sts),
        "cache_distribution": dict(cache_sts),
        "attempts_distribution": dict(att_dist),
        "note": "Operational telemetry over live requests (correctness requires verified reference labels).",
    }


@router.get("/summary")
def analytics_summary(
    model: Optional[str] = None,
    policy: Optional[str] = None,
    status: Optional[str] = None,
    verification_status: Optional[str] = None,
    cache_status: Optional[str] = None,
    since_minutes: Optional[int] = Query(default=None, ge=1, le=43200),
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    path = orch.telemetry.log_path if orch.telemetry is not None else None
    recs = _filter_records(_load_sanitized_records(path), model, policy, status, verification_status, cache_status, since_minutes)
    return _compute_summary(recs)


@router.get("/requests")
def analytics_requests(
    page: int = Query(default=1, ge=1, le=1000),
    page_size: int = Query(default=20, ge=1, le=100),
    model: Optional[str] = None,
    policy: Optional[str] = None,
    status: Optional[str] = None,
    verification_status: Optional[str] = None,
    cache_status: Optional[str] = None,
    since_minutes: Optional[int] = Query(default=None, ge=1, le=43200),
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    path = orch.telemetry.log_path if orch.telemetry is not None else None
    recs = _filter_records(_load_sanitized_records(path), model, policy, status, verification_status, cache_status, since_minutes)
    recs_desc = list(reversed(recs))
    total = len(recs_desc)
    start = (page - 1) * page_size
    items = recs_desc[start : start + page_size]
    return {"total": total, "page": page, "page_size": page_size, "items": items}


@router.get("/latency")
def analytics_latency(orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    path = orch.telemetry.log_path if orch.telemetry is not None else None
    recs = _load_sanitized_records(path)[-100:]
    points = [
        {
            "request_id": r.get("request_id"),
            "timestamp_utc": r.get("timestamp_utc"),
            "model": r.get("final_selected_model") or r.get("selected_candidate"),
            "policy": r.get("policy_name"),
            "total_user_latency_ms": r.get("total_user_latency_ms"),
            "inference_runtime_ms": r.get("inference_runtime_ms"),
            "feature_extraction_ms": r.get("feature_extraction_ms"),
            "queue_wait_ms": r.get("queue_wait_ms"),
            "model_switch_ms": r.get("model_switch_ms"),
        }
        for r in recs
    ]
    return {"sample_count": len(points), "series": points}


@router.get("/resources")
def analytics_resources(orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    path = orch.telemetry.log_path if orch.telemetry is not None else None
    recs = _load_sanitized_records(path)[-100:]
    points = [
        {
            "request_id": r.get("request_id"),
            "timestamp_utc": r.get("timestamp_utc"),
            "model": r.get("final_selected_model") or r.get("selected_candidate"),
            "sampled_peak_system_ram_mb": r.get("sampled_peak_system_ram_mb"),
            "sampled_peak_process_tree_private_mb": r.get("sampled_peak_process_tree_private_mb"),
            "pre_inference_available_ram_mb": r.get("pre_inference_available_ram_mb"),
        }
        for r in recs
    ]
    return {"sample_count": len(points), "series": points}


@router.get("/recovery")
def analytics_recovery(orch: InferenceOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    path = orch.telemetry.log_path if orch.telemetry is not None else None
    recs = _load_sanitized_records(path)
    events = [
        {
            "request_id": r.get("request_id"),
            "timestamp_utc": r.get("timestamp_utc"),
            "policy_name": r.get("policy_name"),
            "initial_model": r.get("initial_selected_model"),
            "final_model": r.get("final_selected_model"),
            "final_source": r.get("final_source"),
            "attempt_count": r.get("attempt_count"),
            "recovery_action": r.get("recovery_action"),
            "recovery_reason": r.get("recovery_reason"),
            "initial_verification": r.get("initial_verification"),
            "final_verification": r.get("final_verification"),
            "attempts": r.get("attempts"),
        }
        for r in recs
        if r.get("final_verification") is not None or (r.get("attempt_count") or 1) > 1
    ]
    return {"sample_count": len(events), "events": list(reversed(events[-50:]))}


@router.get("/export")
def analytics_export(
    format: str = Query(default="json", pattern="^(json|csv)$"),
    orch: InferenceOrchestrator = Depends(get_orchestrator),
) -> Response:
    path = orch.telemetry.log_path if orch.telemetry is not None else None
    recs = _load_sanitized_records(path)
    if format == "json":
        return Response(
            content=json.dumps({"exported_records": len(recs), "records": recs}, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="routemind_sanitized_telemetry.json"'},
        )
    buf = io.StringIO()
    cols = [
        "request_id", "timestamp_utc", "query_sha256", "query_chars", "policy_name",
        "selected_candidate", "final_selected_model", "final_source", "outcome_status",
        "attempt_count", "recovery_action", "total_user_latency_ms", "inference_runtime_ms",
        "sampled_peak_process_tree_private_mb", "response_cache_status",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for r in recs:
        writer.writerow({c: _csv_safe_cell(r.get(c)) for c in cols})
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="routemind_sanitized_telemetry.csv"'},
    )
