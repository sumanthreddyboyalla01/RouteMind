"""Exact response cache with deterministic full-context SHA-256 keys and provenance."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from backend.caching.admission import CACHE_POLICY_VERSION, CacheAdmissionPolicy
from backend.caching.storage import CACHE_SCHEMA_VERSION, SQLiteCacheStore
from backend.verification.base import VerificationResult

EXACT_TEMPLATE_VERSION = "routemind_prompt_tpl_v3"
VERIFICATION_VERSION = "routemind_verif_v4"


class ExactCacheLookupResult(BaseModel):
    """Exact cache lookup result carrying cache provenance."""

    hit: bool
    tier: Optional[str] = None  # "memory" | "sqlite"
    cache_key: str
    lookup_ms: float
    response_text: Optional[str] = None
    model_id: Optional[str] = None
    model_digest: Optional[str] = None
    verification_status: Optional[str] = None
    verification_scope: Optional[str] = None
    created_at_utc: Optional[str] = None
    cache_policy_version: Optional[str] = None
    miss_reason: Optional[str] = None


class ExactResponseCache:
    """Bounded LRU + opt-in SQLite exact response cache."""

    def __init__(
        self,
        db_path: Path = Path("data/exact_response_cache.sqlite"),
        ttl_seconds: float = 3600.0,
        max_entries: int = 1024,
        max_storage_bytes: int = 16 * 1024 * 1024,
        memory_max_entries: int = 256,
        admission_policy: Optional[CacheAdmissionPolicy] = None,
    ) -> None:
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self.admission = admission_policy or CacheAdmissionPolicy()
        self.store = SQLiteCacheStore(
            db_path=db_path,
            table_name="exact_responses",
            max_entries=max_entries,
            max_storage_bytes=max_storage_bytes,
            memory_max_entries=memory_max_entries,
            schema_version=CACHE_SCHEMA_VERSION,
        )
        self.lookups = 0
        self.hits = 0

    @staticmethod
    def build_key(
        *,
        query: str,
        system_prompt: Optional[str] = None,
        source_text: Optional[str] = None,
        conversation_context: Optional[str] = None,
        prompt_template_version: str = EXACT_TEMPLATE_VERSION,
        model_id: str,
        model_digest: Optional[str] = None,
        num_ctx: int = 1024,
        max_output_tokens: int = 128,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        policy_name: str = "balanced",
        router_artifact_version: Optional[str] = None,
        verification_version: str = VERIFICATION_VERSION,
        verification_mode: str = "verified",
        verified_mode: bool = True,
        recovery_profile: str = "balanced",
        max_attempts: int = 2,
        max_model_transitions: int = 1,
        expected_json_schema: Optional[dict[str, Any]] = None,
        required_fields: Optional[list[str]] = None,
        allowed_labels: Optional[list[str]] = None,
        constraints: Optional[dict[str, Any]] = None,
        namespace: str = "default",
    ) -> tuple[str, str]:
        """Return (sha256_key, source_context_fingerprint)."""
        ctx_fp = hashlib.sha256(
            json.dumps(
                {
                    "system_prompt": system_prompt or "",
                    "source_text": source_text or "",
                    "conversation_context": conversation_context or "",
                    "expected_json_schema": expected_json_schema,
                    "required_fields": list(required_fields or []),
                    "allowed_labels": list(allowed_labels or []),
                    "constraints": dict(constraints or {}),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:24]

        canonical = {
            "schema": CACHE_SCHEMA_VERSION,
            "namespace": namespace,
            "query": query,
            "context_fp": ctx_fp,
            "prompt_template_version": prompt_template_version,
            "model_id": model_id,
            "model_digest": model_digest or "unknown",
            "num_ctx": int(num_ctx),
            "max_output_tokens": int(max_output_tokens),
            "temperature": round(float(temperature), 6),
            "seed": seed,
            "policy_name": policy_name,
            "router_artifact_version": router_artifact_version or "none",
            "verification_version": verification_version,
            "verification_mode": verification_mode,
            "verified_mode": bool(verified_mode),
            "recovery_profile": recovery_profile,
            "max_attempts": int(max_attempts),
            "max_model_transitions": int(max_model_transitions),
        }
        digest = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return digest, ctx_fp

    def lookup(
        self,
        cache_key: str,
        now_ts: Optional[float] = None,
        allow_persistent_reads: Optional[bool] = None,
    ) -> ExactCacheLookupResult:
        t0 = time.perf_counter()
        self.lookups += 1
        allow_disk = (
            self.admission.persist_response_content
            if allow_persistent_reads is None
            else bool(allow_persistent_reads)
        )
        found = self.store.get(cache_key, now_ts=now_ts, allow_persistent_reads=allow_disk)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        if found is None:
            return ExactCacheLookupResult(
                hit=False,
                cache_key=cache_key,
                lookup_ms=lat_ms,
                miss_reason="not_found_or_expired",
            )
        payload, tier = found
        self.hits += 1
        return ExactCacheLookupResult(
            hit=True,
            tier=tier,
            cache_key=cache_key,
            lookup_ms=lat_ms,
            response_text=payload.get("response_text"),
            model_id=payload.get("model_id"),
            model_digest=payload.get("model_digest"),
            verification_status=payload.get("verification_status"),
            verification_scope=payload.get("verification_scope"),
            created_at_utc=payload.get("created_at_utc"),
            cache_policy_version=payload.get("cache_policy_version"),
        )

    def admit_and_store(
        self,
        *,
        cache_key: str,
        source_context_fingerprint: str,
        namespace: str,
        query: str,
        response_text: str,
        model_id: str,
        model_digest: Optional[str],
        execution_status: str,
        done_reason: Optional[str],
        verification: Optional[VerificationResult],
        generation_settings: dict[str, Any],
        allow_cache_flag: bool = True,
        persist_opt_in: Optional[bool] = None,
        system_prompt: Optional[str] = None,
        source_text: Optional[str] = None,
        conversation_context: Optional[str] = None,
    ) -> str:
        """Apply CacheAdmissionPolicy and store only eligible responses cleanly."""
        decision = self.admission.evaluate(
            query=query,
            response_text=response_text,
            execution_status=execution_status,
            done_reason=done_reason,
            verification=verification,
            allow_cache_flag=allow_cache_flag,
            persist_opt_in_override=persist_opt_in,
            system_prompt=system_prompt,
            source_text=source_text,
            conversation_context=conversation_context,
        )
        if not decision.admit_exact_memory:
            return decision.reason

        now_utc = datetime.now(timezone.utc).isoformat()
        exp_ts = time.time() + self.ttl_seconds
        payload = {
            "namespace": namespace,
            "model_id": model_id,
            "model_digest": model_digest or "unknown",
            "response_text": response_text,
            "created_at_utc": now_utc,
            "expires_at": exp_ts,
            "verification_status": verification.status if verification else "UNSUPPORTED",
            "verification_scope": verification.scope if verification else "unsupported",
            "generation_settings": generation_settings,
            "source_context_fingerprint": source_context_fingerprint,
            "cache_policy_version": CACHE_POLICY_VERSION,
        }
        if decision.admit_exact_persistent:
            self.store.put_persistent(
                key=cache_key,
                namespace=namespace,
                model_id=model_id,
                payload=payload,
                ttl_seconds=self.ttl_seconds,
            )
            return "stored_exact_persistent"

        # Default privacy-safe behavior: volatile memory LRU only unless persistent content is opted in
        self.store.put_memory_only(cache_key, payload, expires_at=exp_ts)
        return "stored_exact_memory_only"

    def invalidate(self, model_id: Optional[str] = None, namespace: Optional[str] = None) -> int:
        return self.store.invalidate(model_id=model_id, namespace=namespace)

    def clear(self) -> int:
        return self.store.clear()

    def stats(self) -> dict[str, Any]:
        st = self.store.stats()
        st["lookups"] = self.lookups
        st["hits"] = self.hits
        st["hit_rate"] = (self.hits / self.lookups) if self.lookups else 0.0
        st["persist_response_content"] = self.admission.persist_response_content
        return st
