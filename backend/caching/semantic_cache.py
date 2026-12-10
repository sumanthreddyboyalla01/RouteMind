"""Conservative semantic response cache requiring equivalence validation guards (disabled by default)."""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from pydantic import BaseModel, Field

from backend.caching.admission import CACHE_POLICY_VERSION, CacheAdmissionPolicy
from backend.caching.exact_cache import EXACT_TEMPLATE_VERSION, VERIFICATION_VERSION
from backend.caching.storage import CACHE_SCHEMA_VERSION, SQLiteCacheStore
from backend.verification.base import VerificationResult

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_CODE_ENTITY_RE = re.compile(r"\b[A-Z]{2,}-\d+\b|\b[A-Z][a-zA-Z0-9_]*\d+[a-zA-Z0-9_]*\b")
_NEGATION_RE = re.compile(r"\b(?:no|not|never|neither|without|except|excluding|cannot|can't|won't|non)\b", re.I)
_CURRENCY_RE = re.compile(r"(\$|USD|EUR|GBP|INR|₹|€|£)", re.I)
_UNIT_RE = re.compile(r"\b(km|m|cm|mm|kg|g|lb|lbs|ms|seconds|minutes|hours|days|years|%|percent|mb|gb)\b", re.I)
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{1,2}-\d{1,2}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?|\d{4})\b", re.I)
_QUOTED_RE = re.compile(r"[\"']([^\"']+)[\"']")
_TEMPORAL_QUERY_RE = re.compile(r"\b(?:today|yesterday|tomorrow|current|currently|latest|right\s+now)\b", re.I)
_AMBIGUOUS_DEICTIC_RE = re.compile(r"\b(?:do that|convert it|convert this|explain this|same thing|do the same|repeat it)\b", re.I)


def extract_equivalence_signature(query: str) -> dict[str, Any]:
    """Extract critical invariant slots whose change invalidates semantic cache equivalence."""
    q_low = query.lower()
    if "json" in q_low:
        intent = "structured_json"
    elif any(w in q_low for w in ("extract", "invoice", "find the", "find ", "locate", "retrieve")):
        intent = "extraction"
    elif any(w in q_low for w in ("classify", "sentiment", "true or false", "yes or no")):
        intent = "classification"
    elif any(w in q_low for w in ("calculate", "multiply", "multiplied", "product", "sum", "plus", "minus", "divided", "divide", "add", "subtract", "times", "*", "+", "/", "-")):
        intent = "arithmetic"
    else:
        intent = "general"

    return {
        "intent": intent,
        "numbers": _NUM_RE.findall(query),
        "entities": sorted(set(_CODE_ENTITY_RE.findall(query))),
        "quoted": sorted(set(q.strip().lower() for q in _QUOTED_RE.findall(query))),
        "negations": sorted(set(n.lower() for n in _NEGATION_RE.findall(query))),
        "currencies": sorted(set(c.upper() for c in _CURRENCY_RE.findall(query))),
        "units": sorted(set(u.lower() for u in _UNIT_RE.findall(query))),
        "dates": sorted(set(d.lower() for d in _DATE_RE.findall(query))),
        "temporal": bool(_TEMPORAL_QUERY_RE.search(query)),
    }


def validate_semantic_equivalence(
    query: str,
    candidate_sig: dict[str, Any],
    *,
    source_context_fp: str,
    cand_source_context_fp: str,
    model_id: str,
    cand_model_id: str,
    model_digest: Optional[str],
    cand_model_digest: Optional[str],
    verification_version: str,
    cand_verification_version: str,
    namespace: str,
    cand_namespace: str,
) -> tuple[bool, Optional[str]]:
    """Verify strict invariants so near-neighbor non-equivalent queries NEVER falsely hit."""
    if namespace != cand_namespace:
        return False, "namespace_mismatch"
    if source_context_fp != cand_source_context_fp:
        return False, "context_or_instruction_mismatch"
    if model_id != cand_model_id or (model_digest or "unknown") != (cand_model_digest or "unknown"):
        return False, "model_or_digest_mismatch"
    if verification_version != cand_verification_version:
        return False, "verification_version_mismatch"

    q_sig = extract_equivalence_signature(query)
    if _AMBIGUOUS_DEICTIC_RE.search(query):
        return False, "ambiguous_deictic_intent"
    if q_sig["temporal"] or candidate_sig.get("temporal"):
        return False, "temporal_query_disallowed"
    if q_sig["intent"] != candidate_sig.get("intent"):
        return False, "task_intent_mismatch"
    if q_sig["numbers"] != candidate_sig.get("numbers"):
        return False, "numeric_value_mismatch"
    if q_sig["entities"] != candidate_sig.get("entities"):
        return False, "entity_identifier_mismatch"
    if q_sig["quoted"] != candidate_sig.get("quoted"):
        return False, "quoted_literal_mismatch"
    if q_sig["negations"] != candidate_sig.get("negations"):
        return False, "negation_polarity_mismatch"
    if q_sig["currencies"] != candidate_sig.get("currencies"):
        return False, "currency_mismatch"
    if q_sig["units"] != candidate_sig.get("units"):
        return False, "unit_mismatch"
    if q_sig["dates"] != candidate_sig.get("dates"):
        return False, "date_mismatch"
    return True, None


class SemanticCacheLookupResult(BaseModel):
    """Result of a semantic response lookup with explicit rejection diagnostics."""

    hit: bool
    similarity: Optional[float] = None
    lookup_ms: float = 0.0
    response_text: Optional[str] = None
    source_query_hash: Optional[str] = None
    model_id: Optional[str] = None
    model_digest: Optional[str] = None
    verification_status: Optional[str] = None
    verification_scope: Optional[str] = None
    created_at_utc: Optional[str] = None
    rejection_reasons: list[str] = Field(default_factory=list)


class SemanticResponseCache:
    """Conservative local-embedding response cache (disabled by default until validated)."""

    def __init__(
        self,
        db_path: Path = Path("data/semantic_response_cache.sqlite"),
        enabled: bool = False,
        similarity_threshold: float = 0.88,
        ttl_seconds: float = 3600.0,
        max_entries: int = 512,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        admission_policy: Optional[CacheAdmissionPolicy] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.similarity_threshold = float(similarity_threshold)
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self.embed_fn = embed_fn
        self.admission = admission_policy or CacheAdmissionPolicy(semantic_cache_enabled=enabled)
        self.store = SQLiteCacheStore(
            db_path=db_path,
            table_name="semantic_responses",
            max_entries=max_entries,
            max_storage_bytes=16 * 1024 * 1024,
            memory_max_entries=256,
            schema_version=CACHE_SCHEMA_VERSION,
        )
        # In-memory entries complement volatile cache when persist_response_content=False
        self._mem_items: dict[str, dict[str, Any]] = {}
        self.lookups = 0
        self.hits = 0
        self.rejections = 0

    def _compute_embedding(self, text: str) -> Optional[np.ndarray]:
        if self.embed_fn is None:
            return None
        vec = np.asarray(self.embed_fn(text), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 1e-8 else vec

    def lookup(
        self,
        *,
        query: str,
        system_prompt: Optional[str] = None,
        source_text: Optional[str] = None,
        conversation_context: Optional[str] = None,
        model_id: str,
        model_digest: Optional[str] = None,
        verification_version: str = VERIFICATION_VERSION,
        namespace: str = "default",
        now_ts: Optional[float] = None,
    ) -> SemanticCacheLookupResult:
        t0 = time.perf_counter()
        if not self.enabled:
            return SemanticCacheLookupResult(
                hit=False,
                lookup_ms=(time.perf_counter() - t0) * 1000.0,
                rejection_reasons=["semantic_cache_disabled"],
            )

        self.lookups += 1
        now = time.time() if now_ts is None else float(now_ts)
        q_vec = self._compute_embedding(query)
        if q_vec is None:
            self.rejections += 1
            return SemanticCacheLookupResult(
                hit=False,
                lookup_ms=(time.perf_counter() - t0) * 1000.0,
                rejection_reasons=["no_embedding_provider"],
            )

        ctx_fp = hashlib.sha256(
            f"{system_prompt or ''}|{source_text or ''}|{conversation_context or ''}".encode("utf-8")
        ).hexdigest()[:24]

        # Merge persistent valid records + memory-only non-expired records
        candidates_map: dict[str, dict[str, Any]] = {
            k: v
            for k, v in self._mem_items.items()
            if float(v.get("expires_at", 0.0)) > now
        }
        for row in self.store.list_valid_persistent(namespace=namespace, now_ts=now):
            candidates_map.setdefault(str(row.get("cache_key")), row)

        best_sim = -1.0
        best_match: Optional[dict[str, Any]] = None
        reasons: list[str] = []

        for item in candidates_map.values():
            c_vec = np.asarray(item["embedding"], dtype=np.float32)
            if c_vec.shape != q_vec.shape:
                continue
            sim = float(np.dot(q_vec, c_vec))
            if sim < self.similarity_threshold:
                continue

            ok_eq, rej_reason = validate_semantic_equivalence(
                query,
                item["signature"],
                source_context_fp=ctx_fp,
                cand_source_context_fp=item["context_fp"],
                model_id=model_id,
                cand_model_id=item["model_id"],
                model_digest=model_digest,
                cand_model_digest=item.get("model_digest"),
                verification_version=verification_version,
                cand_verification_version=item.get("verification_version", VERIFICATION_VERSION),
                namespace=namespace,
                cand_namespace=item.get("namespace", "default"),
            )
            if not ok_eq:
                if rej_reason and rej_reason not in reasons:
                    reasons.append(rej_reason)
                continue
            if sim > best_sim:
                best_sim = sim
                best_match = item

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if best_match is None:
            self.rejections += 1
            if not reasons:
                reasons.append("below_similarity_threshold")
            return SemanticCacheLookupResult(
                hit=False,
                similarity=best_sim if best_sim >= 0.0 else None,
                lookup_ms=lat_ms,
                rejection_reasons=reasons,
            )

        self.hits += 1
        return SemanticCacheLookupResult(
            hit=True,
            similarity=best_sim,
            lookup_ms=lat_ms,
            response_text=best_match.get("response_text"),
            source_query_hash=best_match.get("query_hash"),
            model_id=best_match.get("model_id"),
            model_digest=best_match.get("model_digest"),
            verification_status=best_match.get("verification_status"),
            verification_scope=best_match.get("verification_scope"),
            created_at_utc=best_match.get("created_at_utc"),
        )

    def admit_and_store(
        self,
        *,
        query: str,
        system_prompt: Optional[str] = None,
        source_text: Optional[str] = None,
        conversation_context: Optional[str] = None,
        response_text: str,
        model_id: str,
        model_digest: Optional[str],
        execution_status: str,
        done_reason: Optional[str],
        verification: Optional[VerificationResult],
        verification_version: str = VERIFICATION_VERSION,
        namespace: str = "default",
        allow_cache_flag: bool = True,
        persist_opt_in: Optional[bool] = None,
    ) -> str:
        if not self.enabled:
            return "semantic_cache_disabled"
        decision = self.admission.evaluate(
            query=query,
            response_text=response_text,
            execution_status=execution_status,
            done_reason=done_reason,
            verification=verification,
            allow_cache_flag=allow_cache_flag,
            persist_opt_in_override=persist_opt_in,
        )
        if not decision.admit_semantic:
            return decision.reason

        vec = self._compute_embedding(query)
        if vec is None:
            return "no_embedding_provider"

        q_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:24]
        ctx_fp = hashlib.sha256(
            f"{system_prompt or ''}|{source_text or ''}|{conversation_context or ''}".encode("utf-8")
        ).hexdigest()[:24]
        key = hashlib.sha256(
            f"{namespace}|{model_id}|{model_digest}|{ctx_fp}|{q_hash}".encode("utf-8")
        ).hexdigest()

        exp_ts = time.time() + self.ttl_seconds
        payload = {
            "cache_key": key,
            "namespace": namespace,
            "query_hash": q_hash,
            "context_fp": ctx_fp,
            "model_id": model_id,
            "model_digest": model_digest or "unknown",
            "verification_version": verification_version,
            "verification_status": verification.status if verification else "UNSUPPORTED",
            "verification_scope": verification.scope if verification else "unsupported",
            "response_text": response_text,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "expires_at": exp_ts,
            "signature": extract_equivalence_signature(query),
            "embedding": vec.tolist(),
            "template_version": EXACT_TEMPLATE_VERSION,
            "cache_policy_version": CACHE_POLICY_VERSION,
        }

        if decision.admit_exact_persistent:
            self.store.put_persistent(
                key=key,
                namespace=namespace,
                model_id=model_id,
                payload=payload,
                ttl_seconds=self.ttl_seconds,
            )
            return "stored_semantic_persistent"

        self._mem_items[key] = payload
        return "stored_semantic_memory_only"

    def clear(self) -> int:
        self._mem_items.clear()
        return self.store.clear()

    def stats(self) -> dict[str, Any]:
        st = self.store.stats()
        st["enabled"] = self.enabled
        st["lookups"] = self.lookups
        st["hits"] = self.hits
        st["rejections"] = self.rejections
        st["memory_entries"] = max(len(self._mem_items), int(st["memory_entries"]))
        return st
