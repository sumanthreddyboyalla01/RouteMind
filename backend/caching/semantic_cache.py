"""Conservative semantic response cache requiring equivalence validation guards (disabled by default)."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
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

_SUBTRACT_FROM_RE = re.compile(r"\bsubtract\s+([-+]?\d+(?:\.\d+)?)\s+from\s+([-+]?\d+(?:\.\d+)?)\b", re.I)
_MATH_OP_TOKEN_RE = re.compile(
    r"(\bmultiplied\s+by\b|\bproduct\s+of\b|\btimes\b|\bmultiply\b|"
    r"\bdivided\s+by\b|\bquotient\s+of\b|\bdivide\b|"
    r"\bplus\b|\bsum\s+of\b|\badd\b|"
    r"\bminus\b|\bsubtract\b|\bmodulo\b|\bmod\b|"
    r"[+\*/%]|(?<![A-Za-z0-9])\-(?![A-Za-z0-9\-]))",
    re.I,
)
_OUTPUT_FORMAT_RE = re.compile(
    r"\b(digits?|roman(?:\s+numerals?)?|words?|json|yaml|csv|xml|markdown|bullets?|uppercase|lowercase|hex(?:adecimal)?|binary|percentage|sentences?)\b",
    re.I,
)
_PROPER_NON_WRAPPER = frozenset(
    {
        "What", "Find", "Tell", "Give", "Calculate", "Compute", "Evaluate", "Extract",
        "Return", "Output", "Format", "Convert", "Classify", "Write", "Explain",
        "Summarize", "List", "Locate", "Retrieve", "Multiply", "Divide", "Subtract",
        "Add", "Answer", "Check", "Is", "Are", "The", "How", "Why", "When", "Where",
        "Which", "Who", "Roman", "Json", "JSON", "Yaml", "CSV", "XML",
    }
)
_ENTITY_PHRASE_RE = re.compile(
    r"\b(?:capital\s+of|currency\s+of|population\s+of|president\s+of|ceo\s+of|country\s+of|language\s+of)\s+([a-zA-Z][a-zA-Z0-9_\-]{1,32})",
    re.I,
)


def _normalize_format_token(tok: str) -> str:
    t = tok.strip().lower()
    if t.startswith("roman"):
        return "roman"
    if t.startswith("digit"):
        return "digit"
    if t.startswith("word"):
        return "word"
    if t.startswith("bullet"):
        return "bullet"
    if t.startswith("sentence"):
        return "sentence"
    if t.startswith("hex"):
        return "hex"
    return t


def _extract_math_operators(query: str) -> list[str]:
    # Strip dates and hyphenated alphanumeric codes before matching '-' operator
    masked = _DATE_RE.sub(" ", query or "")
    masked = _CODE_ENTITY_RE.sub(" ", masked)
    ops: list[str] = []
    for m in _MATH_OP_TOKEN_RE.finditer(masked):
        raw = m.group(1).lower().strip()
        if raw in ("+", "plus", "sum of", "add"):
            ops.append("+")
        elif raw in ("-", "minus", "subtract"):
            ops.append("-")
        elif raw in ("*", "multiplied by", "product of", "times", "multiply"):
            ops.append("*")
        elif raw in ("/", "divided by", "quotient of", "divide"):
            ops.append("/")
        elif raw in ("%", "mod", "modulo"):
            ops.append("%")
    return ops


def _canonical_context_fp(
    *,
    system_prompt: Optional[str] = None,
    source_text: Optional[str] = None,
    conversation_context: Optional[str] = None,
    verification_mode: str = "verified",
    expected_json_schema: Optional[dict[str, Any]] = None,
    required_fields: Optional[list[str]] = None,
    allowed_labels: Optional[list[str]] = None,
    constraints: Optional[dict[str, Any]] = None,
) -> str:
    canonical_ctx = {
        "system_prompt": system_prompt or "",
        "source_text": source_text or "",
        "conversation_context": conversation_context or "",
        "verification_mode": verification_mode,
        "expected_json_schema": expected_json_schema,
        "required_fields": list(required_fields or []),
        "allowed_labels": list(allowed_labels or []),
        "constraints": dict(constraints or {}),
    }
    return hashlib.sha256(
        json.dumps(canonical_ctx, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:24]


def _extract_target_role(query: str, intent: str) -> Optional[str]:
    if intent != "extraction":
        return None
    m = re.search(
        r"(?:extract|find|identify|get|retrieve|locate|what\s+is)\s+(?:the\s+)?([a-z][a-z0-9_\-\s]{1,40}?)(?:\s+(?:from|inside|in|of)\b|$|[.?!,:])",
        query or "",
        re.I,
    )
    if not m:
        return None
    n = re.sub(r"[^a-z0-9]+", "_", m.group(1).strip().lower()).strip("_")
    for suffix in ("_number", "_num", "_id", "_code", "_value"):
        if n.endswith(suffix) and len(n) > len(suffix):
            n = n[: -len(suffix)]
    if n in ("following", "text", "value", "entity", "answer", "item", "source", "this", "sum", "product", "difference", "quotient"):
        return None
    return n or None


def extract_equivalence_signature(query: str) -> dict[str, Any]:
    """Extract critical invariant slots whose change invalidates semantic cache equivalence."""
    q_low = query.lower()
    if "json" in q_low:
        intent = "structured_json"
    elif any(w in q_low for w in ("extract", "invoice", "find the", "find ", "locate", "retrieve")):
        intent = "extraction"
    elif any(w in q_low for w in ("classify", "sentiment", "true or false", "yes or no")):
        intent = "classification"
    elif any(
        w in q_low
        for w in (
            "calculate", "multiply", "multiplied", "product", "sum", "plus",
            "minus", "divided", "divide", "add", "subtract", "times", "*", "+", "/", "-",
        )
    ):
        intent = "arithmetic"
    else:
        intent = "general"

    # Canonical operand order handling ("Subtract 38 from 96" -> ["96", "38"])
    sub_m = _SUBTRACT_FROM_RE.search(query)
    if sub_m and len(_NUM_RE.findall(query)) == 2:
        numbers = [sub_m.group(2), sub_m.group(1)]
    else:
        numbers = _NUM_RE.findall(query)

    proper_entities = {
        tok.lower()
        for tok in re.findall(r"\b[A-Z][a-zA-Z0-9_\-]{1,}\b", query)
        if tok not in _PROPER_NON_WRAPPER
    }
    phrase_entities = {m.group(1).lower() for m in _ENTITY_PHRASE_RE.finditer(query)}
    code_entities = {c for c in _CODE_ENTITY_RE.findall(query)}
    all_entities = sorted(code_entities | proper_entities | phrase_entities)

    format_cues = sorted({_normalize_format_token(tok) for tok in _OUTPUT_FORMAT_RE.findall(query)})

    return {
        "intent": intent,
        "target_role": _extract_target_role(query, intent),
        "numbers": numbers,
        "operators": _extract_math_operators(query),
        "entities": all_entities,
        "quoted": sorted(set(q.strip().lower() for q in _QUOTED_RE.findall(query))),
        "negations": sorted(set(n.lower() for n in _NEGATION_RE.findall(query))),
        "currencies": sorted(set(c.upper() for c in _CURRENCY_RE.findall(query))),
        "units": sorted(set(u.lower() for u in _UNIT_RE.findall(query))),
        "dates": sorted(set(d.lower() for d in _DATE_RE.findall(query))),
        "output_formats": format_cues,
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
    if q_sig["intent"] not in ("arithmetic", "extraction"):
        return False, "unsupported_task_for_semantic_cache"
    if q_sig["intent"] != candidate_sig.get("intent"):
        return False, "task_intent_mismatch"
    if q_sig["intent"] == "extraction":
        if not q_sig["target_role"] or q_sig["target_role"] != candidate_sig.get("target_role"):
            return False, "target_role_mismatch"
    elif q_sig.get("target_role") != candidate_sig.get("target_role"):
        return False, "target_role_mismatch"
    if q_sig["numbers"] != candidate_sig.get("numbers"):
        return False, "numeric_value_mismatch"
    if q_sig["operators"] != (candidate_sig.get("operators") or []):
        return False, "operator_mismatch"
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
    if q_sig["output_formats"] != (candidate_sig.get("output_formats") or []):
        return False, "output_format_mismatch"
    return True, None


class SemanticCacheLookupResult(BaseModel):
    """Structured outcome from conservative semantic cache lookup."""

    hit: bool
    similarity: Optional[float] = None
    lookup_ms: float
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
        max_memory_bytes: int = 8 * 1024 * 1024,
        embed_fn: Optional[Callable[[str], np.ndarray]] = None,
        admission_policy: Optional[CacheAdmissionPolicy] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.similarity_threshold = float(similarity_threshold)
        self.ttl_seconds = max(0.01, float(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self.max_memory_bytes = max(1024, int(max_memory_bytes))
        self.embed_fn = embed_fn
        self.admission = admission_policy or CacheAdmissionPolicy(semantic_cache_enabled=enabled)
        self.store = SQLiteCacheStore(
            db_path=db_path,
            table_name="semantic_responses",
            max_entries=self.max_entries,
            max_storage_bytes=16 * 1024 * 1024,
            memory_max_entries=self.max_entries,
            schema_version=CACHE_SCHEMA_VERSION,
        )
        self._lock = threading.RLock()
        self._mem_items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._mem_bytes: int = 0
        self.lookups = 0
        self.hits = 0
        self.rejections = 0

    def _compute_embedding(self, text: str) -> Optional[np.ndarray]:
        if self.embed_fn is None:
            return None
        vec = np.asarray(self.embed_fn(text), dtype=np.float32)
        if vec.size == 0 or not bool(np.all(np.isfinite(vec))):
            return None
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-8:
            return None
        return vec / norm

    @staticmethod
    def _estimate_entry_bytes(payload: dict[str, Any]) -> int:
        txt_b = len(str(payload.get("response_text") or "").encode("utf-8"))
        sig_b = len(json.dumps(payload.get("signature") or {}, separators=(",", ":")).encode("utf-8"))
        emb_b = len(payload.get("embedding") or []) * 8
        return txt_b + sig_b + emb_b + 512

    def _purge_expired_memory_locked(self, now_ts: float) -> None:
        stale = [k for k, v in self._mem_items.items() if float(v.get("expires_at", 0.0)) <= now_ts]
        for k in stale:
            item = self._mem_items.pop(k, None)
            if item is not None:
                self._mem_bytes = max(0, self._mem_bytes - int(item.get("_bytes", 0)))

    def _put_memory_locked(self, key: str, payload: dict[str, Any], now_ts: float) -> bool:
        self._purge_expired_memory_locked(now_ts)
        est_b = self._estimate_entry_bytes(payload)
        if est_b > self.max_memory_bytes:
            return False
        old = self._mem_items.pop(key, None)
        if old is not None:
            self._mem_bytes = max(0, self._mem_bytes - int(old.get("_bytes", 0)))
        stored = {**payload, "_bytes": est_b}
        self._mem_items[key] = stored
        self._mem_items.move_to_end(key)
        self._mem_bytes += est_b
        while self._mem_items and (
            len(self._mem_items) > self.max_entries or self._mem_bytes > self.max_memory_bytes
        ):
            _, evicted = self._mem_items.popitem(last=False)
            self._mem_bytes = max(0, self._mem_bytes - int(evicted.get("_bytes", 0)))
        return True

    def lookup(
        self,
        *,
        query: str,
        system_prompt: Optional[str] = None,
        source_text: Optional[str] = None,
        conversation_context: Optional[str] = None,
        verification_mode: str = "verified",
        expected_json_schema: Optional[dict[str, Any]] = None,
        required_fields: Optional[list[str]] = None,
        allowed_labels: Optional[list[str]] = None,
        constraints: Optional[dict[str, Any]] = None,
        model_id: str,
        model_digest: Optional[str] = None,
        verification_version: str = VERIFICATION_VERSION,
        namespace: str = "default",
        now_ts: Optional[float] = None,
        semantic_enabled_override: Optional[bool] = None,
        allow_persistent_reads: Optional[bool] = None,
    ) -> SemanticCacheLookupResult:
        t0 = time.perf_counter()
        eff_enabled = self.enabled if semantic_enabled_override is None else bool(semantic_enabled_override)
        if not eff_enabled:
            return SemanticCacheLookupResult(
                hit=False,
                lookup_ms=(time.perf_counter() - t0) * 1000.0,
                rejection_reasons=["semantic_cache_disabled"],
            )

        now = time.time() if now_ts is None else float(now_ts)
        allow_disk = (
            self.admission.persist_response_content
            if allow_persistent_reads is None
            else bool(allow_persistent_reads)
        )

        with self._lock:
            self.lookups += 1
            self._purge_expired_memory_locked(now)
            if allow_disk:
                self.store.purge_expired(now_ts=now)

            q_vec = self._compute_embedding(query)
            if q_vec is None:
                self.rejections += 1
                return SemanticCacheLookupResult(
                    hit=False,
                    lookup_ms=(time.perf_counter() - t0) * 1000.0,
                    rejection_reasons=["no_or_invalid_embedding_provider"],
                )

            ctx_fp = _canonical_context_fp(
                system_prompt=system_prompt,
                source_text=source_text,
                conversation_context=conversation_context,
                verification_mode=verification_mode,
                expected_json_schema=expected_json_schema,
                required_fields=required_fields,
                allowed_labels=allowed_labels,
                constraints=constraints,
            )

            candidates_map: dict[str, dict[str, Any]] = {
                k: v for k, v in self._mem_items.items() if v.get("namespace", "default") == namespace
            }
            if allow_disk:
                for row in self.store.list_valid_persistent(
                    namespace=namespace, now_ts=now, allow_persistent_reads=True
                ):
                    candidates_map.setdefault(str(row.get("cache_key")), row)

            best_sim = -1.0
            best_key: Optional[str] = None
            best_match: Optional[dict[str, Any]] = None
            reasons: list[str] = []

            for k_cand, item in candidates_map.items():
                c_vec = np.asarray(item["embedding"], dtype=np.float32)
                if c_vec.shape != q_vec.shape or not bool(np.all(np.isfinite(c_vec))):
                    continue
                sim = float(np.dot(q_vec, c_vec))
                if not np.isfinite(sim) or sim < self.similarity_threshold:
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
                    best_key = k_cand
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

            if best_key and best_key in self._mem_items:
                self._mem_items.move_to_end(best_key)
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
        verification_mode: str = "verified",
        expected_json_schema: Optional[dict[str, Any]] = None,
        required_fields: Optional[list[str]] = None,
        allowed_labels: Optional[list[str]] = None,
        constraints: Optional[dict[str, Any]] = None,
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
        semantic_enabled_override: Optional[bool] = None,
    ) -> str:
        eff_enabled = self.enabled if semantic_enabled_override is None else bool(semantic_enabled_override)
        if not eff_enabled:
            return "semantic_cache_disabled"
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
            semantic_enabled_override=eff_enabled,
        )
        if not decision.admit_semantic:
            return decision.reason

        vec = self._compute_embedding(query)
        if vec is None:
            return "no_or_invalid_embedding_provider"

        q_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:24]
        ctx_fp = _canonical_context_fp(
            system_prompt=system_prompt,
            source_text=source_text,
            conversation_context=conversation_context,
            verification_mode=verification_mode,
            expected_json_schema=expected_json_schema,
            required_fields=required_fields,
            allowed_labels=allowed_labels,
            constraints=constraints,
        )
        key = hashlib.sha256(
            json.dumps(
                {
                    "schema": CACHE_SCHEMA_VERSION,
                    "namespace": namespace,
                    "model_id": model_id,
                    "model_digest": model_digest or "unknown",
                    "ctx_fp": ctx_fp,
                    "q_hash": q_hash,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        now_ts = time.time()
        exp_ts = now_ts + self.ttl_seconds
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

        with self._lock:
            if self._estimate_entry_bytes(payload) > self.max_memory_bytes:
                return "rejected_oversized_entry"
            if decision.admit_exact_persistent:
                self.store.put_persistent(
                    key=key,
                    namespace=namespace,
                    model_id=model_id,
                    payload=payload,
                    ttl_seconds=self.ttl_seconds,
                )
                return "stored_semantic_persistent"

            if not self._put_memory_locked(key, payload, now_ts):
                return "rejected_oversized_entry"
            return "stored_semantic_memory_only"

    def clear(self) -> int:
        with self._lock:
            self._mem_items.clear()
            self._mem_bytes = 0
            return self.store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            st = self.store.stats()
            st["enabled"] = self.enabled
            st["lookups"] = self.lookups
            st["hits"] = self.hits
            st["rejections"] = self.rejections
            st["memory_entries"] = len(self._mem_items)
            st["memory_bytes"] = self._mem_bytes
            return st
