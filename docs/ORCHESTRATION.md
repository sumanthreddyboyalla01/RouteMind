# RouteMind Live Inference Orchestration Architecture

## 1. End-to-End Request Lifecycle (`backend/orchestration/orchestrator.py`)

RouteMind Phase 4 elevates the offline Phase 3 neural router into a live execution engine via `InferenceOrchestrator`:

```mermaid
flowchart TD
    REQ["User / CLI Request (`OrchestrationRequest`)"] --> DL["Single Monotonic `RequestDeadline` Start"]
    DL --> HWS["`HardwareStateManager.get_state()` (TTL Cache + Active Queue Counts)"]
    HWS --> PLAN["`_plan_routing()`: Features + Bounded 2-Tier Embedding Cache + Frozen Multi-Task MLP"]
    PLAN --> FILT["`LivePolicyEngine`: Hard Feasibility Filtering (Availability, Digest, ResourceGuard, Deadline)"]
    FILT -->|No Feasible / Low Confidence| ABST["Structured Abstention or `resource_blocked`"]
    FILT -->|Candidate Selected| SCHED["`ResourceAwareScheduler.acquire_slot()` (Bounded Priority FIFO + RAM Reservation)"]
    SCHED --> RES["`ModelResidencyManager.prepare_model()` (Fresh Hardware Probe + Safe Switch + ResourceGuard Re-check)"]
    RES --> GEN["`OllamaInferenceEngine.generate()` inside `residency.active_session()` (Watchdog + Stream Callbacks)"]
    GEN --> TELE["`LiveTelemetryLogger` + `OnlinePerformanceRegistry`"]
    TELE --> OUT["Structured `OrchestrationResponse`"]
```

## 2. Deadline Accounting (`backend/orchestration/deadlines.py`)

- One immutable `RequestDeadline` is anchored at request admission (`start_monotonic`).
- Every internal stage (`hardware_state_probe`, `routing_decision`, scheduler queue wait, `model_load`, and streaming `generation`) consumes time from the same remaining budget; deadlines are never reset per internal step.
- A daemon `threading.Timer` watchdog invokes `engine.cancel_active_request()` if the total budget expires mid-generation.

## 3. Concurrency, Scheduling & Backpressure (`backend/orchestration/scheduler.py`)

- Default concurrency on the CPU-only host is `max_concurrent=1` with a bounded queue (`max_queue_size=16`) scheduled via priority FIFO (`(-priority, seq_id)`).
- Requests failing `ResourceGuard` health or exceeding available memory minus existing active reservations receive immediate `QueueRejectedError` backpressure.
- Explicit `orchestrator.cancel(request_id)` cancels queued tickets immediately or aborts in-flight HTTP streaming.

## 4. Model Residency & Switching-Cost Modeling (`backend/orchestration/residency.py`, `backend/routing/switching_cost.py`)

- `ModelResidencyManager` tracks active generation sessions via reference counts (`active_session(model_id)`), preventing concurrent unload calls from interrupting running inference (`unload_blocked_active`).
- Before loading a different candidate in `single_resident_preference=True` mode, `prepare_model()` unloads idle models first, triggers a tight-freshness `require_fresh_for_model_load()` probe + `invalidate_pid_cache()`, and re-verifies `ResourceGuard`.
- Under the `switching_aware` policy, `compute_switching_aware_utility()` adds `model_transition_ms` directly into `estimated_total_latency_ms` while applying `churn_weight` strictly to hysteresis swap penalties so transition load time is never counted twice.

## 5. Online Operational Registry & Embedding Cache

- `OnlinePerformanceRegistry` (`data/online_performance_registry.json`) aggregates bounded rolling latency, load counts, success rates, and switch frequency per model without ever mutating `models/router/v1/` weights or training priors.
- `PersistentEmbeddingCache` pairs a bounded in-memory LRU (`memory_max_entries=512`) with SQLite persistence keyed by `SHA-256(model_id || model_version || schema_version || text)`.
