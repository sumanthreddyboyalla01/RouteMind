# RouteMind REST & SSE API Reference (`/api/v1`)

All endpoints bind strictly to `127.0.0.1` (default port `8000`, `workers=1`) via [main.py](file:///d:/Project2/backend/api/main.py) and enforce loopback `Host`/`Origin` checks, `128 KB` maximum request body limits, local rate limiting, and sanitized server error responses via [middleware.py](file:///d:/Project2/backend/api/middleware.py).

Interactive Swagger/OpenAPI schemas are generated dynamically at runtime at `http://127.0.0.1:8000/api/docs` (`http://127.0.0.1:8000/api/openapi.json`).

---

## System, Health & Hardware Endpoints

- `GET /api/v1/health` — Returns engine health, live Ollama reachability (`127.0.0.1:11434`), Ollama version, frozen router artifact load status (`models/router/v1`), SHA-256 artifact integrity verification result, and process uptime ([health.py](file:///d:/Project2/backend/api/routes/health.py)).
- `GET /api/v1/status` — Returns concise control-plane operational status including resident model list, active concurrency count, and policy exclusions (`qwen3.5:4b`).
- `GET /api/v1/hardware` — Returns the latest timestamped `HardwareStateManager` snapshot (`ram_total_mb`, `ram_available_mb`, `ram_percent`, `cpu_percent`, `cpu_physical_cores`, `cpu_logical_cores`, `ollama_server_rss_mb`, `ollama_runner_rss_mb`, `process_tree_rss_mb`, `process_tree_private_mb`, `gpu_available`, `gpu_memory_status`, `ResourceGuard` status/thresholds) plus the bounded 60-point in-memory time-series ring buffer.
- `GET /api/v1/policies` — Enumerates all supported live routing and adaptive recovery policy descriptors (`switching_aware`, `balanced`, `quality_first`, `latency_first`, `memory_first`, `confidence_abstention`, `small_first_verified`, `small_first_fallback`, `adaptive`, `neural_residency_fallback`, `always_0.5b`, `always_1.5b`, `query_length_heuristic`, `resource_aware_heuristic`).

---

## Live Inference & Streaming Endpoints

Implemented in [inference.py](file:///d:/Project2/backend/api/routes/inference.py):

- `POST /api/v1/inference/generate` — Synchronous end-to-end adaptive execution returning `OrchestrationResponse` (selected model, router probabilities/latency/memory predictions, verification verdicts, bounded recovery attempts, monotonic stage timing breakdown, cache status, and sampled private RAM). Returns **HTTP 503** when Ollama is unreachable and **HTTP 403** if `qwen3.5:4b` is requested while policy-excluded.
- `POST /api/v1/inference/stream` — Server-Sent Events (`text/event-stream`) endpoint emitting genuine runtime lifecycle events (`request.accepted`, `hardware.checked`, `generation.started`, streamed `generation.token` frames in interactive mode, `cache.checked`, `routing.completed`, `model.loading`, `verification.completed`, `recovery.completed`, and terminal `request.completed` / `request.cancelled` / `request.failed`). Supports both `verified_mode: true` (buffered until verification & bounded recovery complete) and `verified_mode: false` (streams raw provisional tokens immediately, then emits final verification metadata cleanly). Integrates HTTP client disconnect cancellation safely.
- `POST /api/v1/inference/explain` — Non-executing pre-flight inspection returning extracted prompt features, embedding cache status, neural router per-candidate predictions, candidate feasibility/exclusions, and selected candidate rationale.
- `POST /api/v1/inference/cancel/{request_id}` — Signals cooperative cancellation on an active orchestrator request (`validate_safe_identifier` enforced).
- `POST /api/v1/inference/compare` — Runs the same query sequentially across 2 to 4 selected policies under a shared scheduler ceiling to observe real switching/verification differences.

---

## Model Registry & Verification Endpoints

Implemented in [models.py](file:///d:/Project2/backend/api/routes/models.py) and [verification.py](file:///d:/Project2/backend/api/routes/verification.py):

- `GET /api/v1/models` — Lists local Ollama models merged with trained router compatibility, expected SHA-256 digest status, operational statistics, residency flags, and `excluded_by_policy` markers (`qwen3.5:4b`).
- `GET /api/v1/models/performance` — Returns per-model operational request statistics and recent latency/memory distributions.
- `GET /api/v1/models/{model_id}` — Inspects a specific model (`qwen2.5:0.5b`, `qwen2.5:1.5b`, etc.).
- `POST /api/v1/models/{model_id}/load` — Explicitly pre-warms a permitted candidate model after enforcing `ResourceGuard` and locking (`HTTP 403` for excluded models).
- `POST /api/v1/models/{model_id}/unload` — Safely unloads a non-busy resident model (`HTTP 409` if actively generating).
- `POST /api/v1/verification/check` — Runs the Phase 5/6 deterministic `VerificationEngine` directly (`ExtractionVerifier` entity grounding, restricted arithmetic AST parser, JSON schema & constraint checks, Python AST syntax check, general corruption/repetition checks). Zero arbitrary host code execution.

---

## Caching, Analytics, Historical Experiments & Settings

- `GET /api/v1/cache/status` & `POST /api/v1/cache/clear` ([cache.py](file:///d:/Project2/backend/api/routes/cache.py)) — Inspect hit/miss counts, storage sizes, privacy persistence status, and selectively clear `exact`, `semantic`, `embedding`, or `all`.
- `GET /api/v1/analytics/summary`, `/requests`, `/latency`, `/resources`, `/recovery`, `/export?format=csv|json` ([analytics.py](file:///d:/Project2/backend/api/routes/analytics.py)) — Aggregated sanitized live telemetry. Strips `opt_in_query_text` and `opt_in_response_text` by default.
- `GET /api/v1/experiments`, `/demo-bundle`, `/{experiment_id}`, `/{experiment_id}/metrics`, `/{experiment_id}/plots`, `/{experiment_id}/plots/{plot_name}` ([experiments.py](file:///d:/Project2/backend/api/routes/experiments.py)) — Strictly allowlisted read-only access to Phase 1–5 recorded experiment reports and diagnostic PNG/SVG plots; rejects directory traversal.
- `GET /api/v1/settings`, `PATCH /api/v1/settings`, `POST /api/v1/settings/reset` ([settings.py](file:///d:/Project2/backend/api/routes/settings.py)) — Persists valid UI/engine defaults in `data/ui_settings.json`. Never allows overriding `ResourceGuard` hardware limits.
