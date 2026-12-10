# RouteMind Runtime Safety, Failure Handling & Privacy Guarantees

## 1. Non-Overridable `ResourceGuard` Enforcement

- **Hard Pre-Load Check**: Immediately before loading any model, `ModelResidencyManager.prepare_model()` calls `HardwareStateManager.require_fresh_for_model_load()` (`load_freshness_s=0.5s`) and runs `ResourceGuard.check_pre_inference()` checking `min_available_ram_mb` (`2,048 MB` unloaded / `1,024 MB` loaded), `max_ram_percent` (`90%`), `critical_ram_percent` (`95%`), and `model_size + safety_margin_mb` (`512 MB`).
- **Neural Predictions Never Override Safety**: `LivePolicyEngine` excludes candidates failing `ResourceGuard` or available RAM margins even if predicted correctness probability is high.
- **Exclusion of `qwen3.5:4b`**: Excluded by default in `LiveCandidateRegistry` (`excluded_models=("qwen3.5:4b",)`), matching Phase 2 hardware safety findings on this 16 GB CPU-only host.

## 2. Artifact Integrity, Digest Verification & Embedding Compatibility

- **Bundle Checksums**: `verify_router_bundle_integrity()` verifies SHA-256 digests of `router_weights.npz`, `model_config.json`, `feature_preprocessor.json`, `calibration.json`, `policy_config.json`, and `candidate_catalog.json` against `metadata.json`. (Phase 4 audit note: `frozen_eval_config.json` self-entry in `metadata.json` is excluded cleanly from forward hash comparison because `frozen_eval_config.json` locks `metadata.json` post-export.)
- **Candidate Digest Guard**: If a runtime model changes digest unexpectedly (`digest_status="mismatch"`) or is newly installed (`unvalidated_new_model`), neural predictions are blocked from executing on that model.
- **No Incompatible Embedding Substitution**: The frozen `424`-input neural router requires exact `384`-d `all-MiniLM-L6-v2` embeddings. `RouterPredictor.score_candidates()` explicitly refuses dimension mismatches (`64`-d `TfidfSvd` vectors are never substituted). If MiniLM cannot load safely under RAM limits, the orchestrator degrades explicitly to `resource_aware_heuristic` or abstains with `degraded_reason` recorded.

## 3. Failure & Partial-Stream Semantics

| Failure Condition | Runtime Behavior | Response Status |
| --- | --- | --- |
| Queue full / low RAM backpressure / shutdown | Rejected before queueing | `queue_rejected` |
| Total lifecycle budget exhausted pre/during queue | Aborted cleanly without resetting budget | `timeout` |
| Watchdog / HTTP read timeout after tokens streamed | Stops reading, closes stream, **no retry append** | `partial_timeout` / `partial_cancelled` |
| Permanent errors (`ModelNotFound`, invalid schema) | Immediately surfaced, zero retries | `failed` or `abstained` |
| Transient `RuntimeConnectionError` before output | Bounded retry (`max_operational_retries=1`) if budget > 1.5s | `completed` or `failed` |
| Low RAM detected during `ResidencyManager.prepare_model` | Aborts load safely before Ollama allocates weights | `resource_blocked` |

> **Cancellation Honesty**: Closing the client HTTP stream stops accepting further chunks, sets cancellation state, and requests Ollama cancellation, while acknowledging HTTP stream closure alone does not guarantee instantaneous server thread termination if Ollama's C++ runner is mid-eval.

## 4. Privacy-Conscious Telemetry & Response Cache Safeguards (`backend/monitoring/telemetry.py`, `backend/caching/`)

- `LiveTelemetryLogger` hashes input prompts (`query_sha256`, `query_chars`) and records timing, selection scores, cache status, verification verdicts, and sampled resource peaks while keeping `opt_in_query_text=None` and `opt_in_response_text=None` unless explicit opt-in (`log_content=True`) is enabled.
- `ExactResponseCache` keeps `persist_response_content=False` by default (volatile memory LRU only unless explicitly opted in), rejects sensitive/confidential queries, rejects incomplete/truncated/`INVALID` generations, and isolates namespaces and model digests. Note that SHA-256 keys provide deterministic indexing rather than encryption.
- `SemanticResponseCache` is disabled by default (`enabled=False`) and restricts cross-query reuse to verified non-temporal entries passing strict numeric, entity, quoted-literal, negation, currency, unit, date, context, and digest equality checks.
- Unmeasurable GPU VRAM or timing metrics stay `null` (`None`), never `0.0`.

## 5. Phase 6 Web Server & Settings Boundaries

- FastAPI executes strictly bound to `127.0.0.1` (`workers=1`) with `LocalSecurityMiddleware` checking `Host`, `Origin`, `128 KB` body limits (`HTTP 413`), and sliding-window request rate limits (`HTTP 429`).
- User edits through `PATCH /api/v1/settings` are persisted locally in `data/ui_settings.json` and cannot weaken `ResourceGuard` (`min_available_ram_mb`, `max_ram_percent`, `critical_ram_percent`, `safety_margin_mb`) or bypass the `qwen3.5:4b` policy exclusion (`HTTP 403`).
- `ExactResponseCache` (`persist_response_content=False`) and `analytics.py` (strips `opt_in_query_text`/`opt_in_response_text`) remain privacy-redacted by default. See [docs/SECURITY_AND_PRIVACY.md](SECURITY_AND_PRIVACY.md).
