# RouteMind Phase 5 Exact & Conservative Semantic Response Caching

## 1. Exact Response Cache (`backend/caching/exact_cache.py`)

`ExactResponseCache` hashes complete normalized execution context cleanly using canonical JSON SHA-256 (`ExactResponseCache.build_key`):
- Query text, `system_prompt`, `source_text`, and `conversation_context`
- `prompt_template_version` (`routemind_prompt_tpl_v1`) & `verification_version` (`routemind_verif_v1`)
- Selected `model_id` and verified `model_digest`
- Generation parameters (`num_ctx`, `max_output_tokens`, `temperature`, `seed`)
- `policy_name`, `router_artifact_version`, and isolated user/session `namespace`

Backed by `SQLiteCacheStore` (`storage.py`) with bounded in-memory LRU, configurable `max_entries`, `max_storage_bytes`, TTL expiration, thread-safe WAL/DELETE connection closing, and manual invalidation/clearing (`python -m backend.cli cache clear`).

---

## 2. Privacy & Admission Safeguards (`backend/caching/admission.py`)

- **Opt-In Disk Persistence**: `persist_response_content=False` by default — eligible entries stay inside the volatile memory LRU (`stored_exact_memory_only`) rather than writing prompt/response payloads unencrypted to SQLite unless explicitly opted in.
- **Safety Rejections**: Incomplete (`status != "completed"`), truncated (`done_reason="length"`), empty, `INVALID`/`ERROR`, and sensitive/confidential queries (e.g., matching `password`, `secret`, `api_key`, `ssn`, `confidential`) are rejected from both memory and disk caching.
- **Hash Note**: SHA-256 cache keys provide collision-resistant indexing, not cryptographic encryption of stored payloads.

---

## 3. Conservative Semantic Cache (`backend/caching/semantic_cache.py` & `validation.py`)

- **Disabled by Default (`enabled=False`)**: Must be explicitly enabled (`--semantic-cache`), and admits **only** non-temporal, non-sensitive responses whose domain check returned `status="VERIFIED"` (`semantic_verified=True`). Open-ended `UNCERTAIN` responses are never promoted to semantic reuse.
- **Mandatory Invariant Equivalence Guards**: Even above the cosine similarity threshold (`0.72` tested), candidates are rejected on mismatches in:
  - `namespace`, `source_context_fp` (system/source/conversation), `model_id`/`model_digest`, `verification_version`
  - Temporal markers (`today`, `yesterday`, `latest`, etc.)
  - Task intent (`arithmetic`, `extraction`, `structured_json`, `classification`, `general`)
  - Exact numeric values, entity codes (`INV-9042` vs `INV-9043`), quoted literals, negation markers (`not`/`never`/`no`), currencies, units, and dates.

### Validated Adversarial Results (`results/adaptive_eval_v5`)

Tested cleanly with real local `all-MiniLM-L6-v2` embeddings across disjoint dev (`n=5`) and held-out (`n=10`) adversarial suites:
- **Dev Suite**: `100%` equivalent hit rate (`2/2`), `100%` precision, **`0.0%` false reuse rate** (`3/3` numeric/entity/negation traps rejected, `6.77 ms` mean lookup).
- **Held-Out Suite**: `100%` equivalent hit rate (`2/2`, similarity `0.790–0.856`), `100%` precision, **`0.0%` false reuse rate** (`8/8` numeric, date, unit, currency, source context, instruction, model version, and expired traps rejected, `5.50 ms` mean lookup).
- **Live Exact Cache**: `364.69 ms` uncached miss -> **`3.74 ms`** exact memory hit (`0.014 ms` lookup, **~97x speedup** on CPU).
