# RouteMind Architecture

## 1. System Overview

RouteMind is a hardware-aware adaptive LLM routing and local inference optimization system designed to execute open-weight language models locally on consumer hardware while minimizing latency and memory overhead without sacrificing response quality.

## 2. Target Full-System Pipeline (Phases 1–7)

```mermaid
flowchart TD
    Q["User Query"] --> V["Input Validation (Planned: Phase 6)"]
    V --> SFE["Semantic Feature Extraction (Implemented: Phase 3)"]
    SFE --> QCE["Lexical & Query Complexity Features (Implemented: Phase 3)"]
    QCE --> HRP["Hardware Resource Profiling (Implemented: Phase 1-2)"]
    HRP --> NMR["Multi-Task Neural Router (Implemented: Phase 3)"]
    NMR --> LMS["Live Policy, Residency & Scheduler (Implemented: Phase 4)"]
    LMS --> IE["Inference Execution (Implemented: Phase 1-2, Streaming/Cancel)"]
    IE --> RQV["Response Quality Verification (Implemented: Phase 5)"]
    RQV -->|Pass| RD["Response Delivery & Cache Admission (Phase 5 / Phase 6 API)"]
    RQV -->|Invalid| CBF["Budget-Constrained Fallback & Recovery (Implemented: Phase 5)"]
    CBF --> RD
    RD --> PL["Performance Logging & Labels (Implemented: Phase 1-2)"]
    PL --> FRI["Feedback & Router Training Pipeline (Implemented: Phase 3)"]
```

## 3. Phase 1 & Phase 2 Implemented Components

Phase 1 + Phase 2 establish local inference, hardware-safe profiling, dataset engineering, resumable cross-model benchmarking, and training-label export:

1. **Configuration (`backend/config/settings.py`)**
   - Pydantic-typed `InferenceSettings`, `MonitoringSettings`, `ResourceSafetySettings`, and `RouteMindSettings`.
   - Zero hardcoded machine paths; configurable via environment variable `ROUTEMIND_OLLAMA_URL` and CLI flags.

2. **Local Inference Abstraction (`backend/inference/`)**
   - `BaseInferenceEngine` (`base.py`): Runtime-agnostic abstract interface enabling future `llama.cpp` integration without altering callers or benchmarks.
   - `OllamaInferenceEngine` (`ollama_client.py`): Synchronous `httpx` client communicating exclusively with the local Ollama HTTP API (`/api/tags`, `/api/ps`, `/api/version`, `/api/generate`).
   - Supports separate connection and inference timeouts, optional NDJSON streaming (capturing TTFT), explicit model loading (`load_model`) and unloading (`unload_model`), per-attempt cold-start vs. warm-start tracking, active-request cancellation, and controlled exponential-backoff retries limited to transient errors.
   - Missing or unsupported timing fields are preserved as `None` (never coerced to `0.0`).

3. **Hardware Resource Profiler & Safety Guard (`backend/monitoring/`)**
   - `hardware_profiler.py`: Uses `psutil` for CPU utilization, system RAM (`used`, `available`, `total`, `percent`), current Python process RSS, and full Ollama process-tree separation (`ollama_server_rss_mb`, `ollama_runner_rss_mb`, `process_tree_rss_mb`, and non-overlapping `process_tree_private_mb` via USS/private bytes).
   - Queries `nvidia-smi` when available and gracefully degrades to CPU-only telemetry when no NVIDIA GPU or driver is present.
   - `ResourceMonitorSession` samples before, periodically during (default 200 ms interval), and after inference, recording `profiling_overhead_ms`, memory deltas relative to baseline, `sampled_peak` markers, and `energy_measured: false`.
   - `resource_guard.py`: Enforces `min_available_ram_mb`, `max_ram_percent`, `critical_ram_percent`, model-footprint headroom checks, and sustained pressure detection, halting scheduling and unloading models before OOM thrashing.

4. **Dataset Engineering, Validation & Grouped Splitting (`backend/datasets/`)**
   - `schema.py`: 19-field `DatasetSample` schema with provenance, licensing, `template_family_id`, `duplicate_group_id`, and split fields.
   - `public_sources.py` & `generators.py`: Combines verified ungated public subsets (`openai/gsm8k`, `stanfordnlp/snli`, `rajpurkar/squad`, `tau/commonsense_qa`) with deterministic Python-verified generators across 10 task categories.
   - `quality.py` & `splitter.py`: Performs exact/normalized deduplication, 6-gram shingle near-duplicate clustering, `dev_v1.jsonl` overlap pinning, and grouped ~70/15/15 train/validation/test splitting with zero template or duplicate-group leakage.

5. **Automated Evaluation & Label/Target Construction (`backend/evaluation/`)**
   - `evaluator.py`: Independent evaluation engine supporting `exact_match`, `normalized_exact_match` (with `acceptable_answers`), `numeric`, `classification`, `json_valid`, `structured_json_fields`, and `code_test_cases` (AST-only static checks; execution deferred unless an isolated Docker container sandbox is enabled).
   - `labels.py`: Generates 21-field `ModelPerformanceLabel` records (`model_performance.jsonl`) and multi-objective Pareto `RoutingTargetRecord` entries (`routing_targets.jsonl`) with explicit abstention (`abstain_none_correct`, `abstain_insufficient_evidence`).

6. **Resumable Benchmark Runner & Empirical Analytics (`benchmarks/`)**
   - `runner.py`: Incremental `records.jsonl` appends, atomic `checkpoint.json` persistence, strict config-hash validation on `--resume`, `--max-requests` / `--max-runtime-seconds` budgets, sequential model execution with explicit unloading, and signal handling.
   - `reporting.py` & `analytics.py`: Aggregates separated `completed_accuracy` vs. `end_to_end_success_rate`, Wilson 95% confidence intervals, pairwise disagreement matrices, offline oracle upper bound, and pure-Python SVG visualizations.

7. **Phase 3 Semantic Embeddings, Features & Multi-Task Neural Router (`backend/embeddings/`, `backend/features/`, `backend/routing/`, `training/`, `models/router/`)**
   - `backend/embeddings/`: Local `sentence-transformers/all-MiniLM-L6-v2` (384-d) and training-fitted `TfidfSvdEmbeddingProvider` (64-d) backed by SQLite content-hash caching (`PersistentEmbeddingCache`), with explicit `.unload()` memory release.
   - `backend/features/`: Versioned pre-inference `FeatureSchema` with programmatic `validate_no_leakage_features` checks, deterministic lexical/structural extraction, pre-inference hardware state features, training-only candidate priors, and `FeaturePreprocessor` standardization.
   - `backend/routing/` & `training/`: 8 baseline routers, candidate-conditioned `MultiTaskRouterNet` (PyTorch) and masked BCE + normalized Huber training (`trainer.py`, `losses.py`), validation `TemperatureScaler`, multi-objective `RoutingPolicy` enforcing `ResourceGuard`, standalone zero-PyTorch `RouterPredictor` backed by exported `router_weights.npz`, and matplotlib/JSON experiment visualization (`training/visualize.py`).

8. **Phase 4 Live Inference Orchestration (`backend/orchestration/`, `backend/registry/`, `backend/monitoring/`, `backend/routing/`, `backend/cli.py`)**
   - `HardwareStateManager` (`hardware_state.py`): Timestamped hardware snapshots with TTL expiry and mandatory fresh pre-load check before Ollama model loading.
   - `LiveCandidateRegistry` (`model_registry.py`): Discovers installed Ollama models, validates digests against frozen Phase 3 training digests (`VERIFIED_TRAINING_DIGESTS`), excludes `qwen3.5:4b` by default policy, and tracks per-model health/load estimates.
   - `OnlinePerformanceRegistry` (`performance_registry.py`): Accumulates bounded operational latency, load duration, private RAM, and switch counts completely separate from ML training artifacts.
   - `ResourceAwareScheduler` (`scheduler.py`) & `ModelResidencyManager` (`residency.py`): Enforces single-worker CPU concurrency (`max_concurrent=1`), bounded queue backpressure, resource reservations, warm reuse, switch hysteresis, and active-session unload locking.
   - `LivePolicyEngine` (`live_policy.py`) & `SwitchingCostConfig` (`switching_cost.py`): Supports 10 policies (`switching_aware`, `balanced`, `quality_first`, `latency_first`, `memory_first`, `confidence_abstention`, `always_0.5b`, `always_1.5b`, `query_length_heuristic`, `resource_aware_heuristic`) with hard feasibility filtering that never overrides `ResourceGuard`.
   - `InferenceOrchestrator` (`orchestrator.py`), `LiveTelemetryLogger` (`telemetry.py`), & `backend/cli.py`: End-to-end deadline lifecycle (`RequestDeadline`), streaming/cancellation/partial-stream protection, SHA-256 privacy-preserving JSONL telemetry, 2-tier LRU+SQLite embedding cache, and interactive CLI (`status`, `models`, `explain`, `generate`, `chat`, `benchmark`).

9. **Phase 5 Adaptive Verification, Recovery & Response Caching (`backend/verification/`, `backend/recovery/`, `backend/caching/`)**
   - `VerificationEngine` (`engine.py`, `registry.py`, `taxonomy.py`): Separates format validity (`format_valid`) from `semantic_verified` across deterministic AST arithmetic, JSON schema/type validation, source-extraction grounding, constraint satisfaction, classification label validation, static AST Python syntax, and general truncation/repetition checks.
   - `FallbackController` (`controller.py`, `policy.py`, `budget.py`, `corrective_prompts.py`): Executes at most bounded recovery within the single outer scheduler lease using untrusted-data-isolated corrective templates, 4 profiles (`fast`, `balanced`, `reliable`, `memory_constrained`), partial-stream preservation, and strict `ResourceGuard` enforcement.
   - `ExactResponseCache` & `SemanticResponseCache` (`exact_cache.py`, `semantic_cache.py`, `admission.py`, `storage.py`, `validation.py`): Canonical SHA-256 full-context exact caching with volatile memory-only default (`persist_response_content=False`), opt-in SQLite storage, privacy filters, and disabled-by-default semantic caching guarded by numeric/entity/negation/date/unit/currency/context/version equivalence checks.

10. **Phase 6 Full-Stack Control Plane (`backend/api/`, `frontend/`, `scripts/`)**
    - **FastAPI Control Plane (`backend/api/`)**: Single-process ASGI server (`127.0.0.1:8000`, `workers=1`) initializing one shared `InferenceOrchestrator` in `lifespan.py`. Exposes `/api/v1/health`, `/status`, `/hardware`, `/policies`, `/models/*`, `/inference/generate`, `/inference/stream` (SSE verified-buffered vs interactive token stream with `AbortController` disconnect cancel), `/inference/explain`, `/inference/compare`, `/verification/check`, `/cache/*`, `/analytics/*`, allowlisted `/experiments/*`, and `/settings`.
    - **Local Security & Privacy Middleware (`backend/api/middleware.py`)**: Enforces loopback `Host`/`Origin` checks, `128 KB` payload bounds, local rate limiting, `validate_safe_identifier` traversal prevention, sanitized errors, and non-overridable `ResourceGuard` safety bounds.
    - **React + TypeScript Control Plane (`frontend/`)**: 11 responsive views built with Vite + Tailwind CSS + Recharts + Lucide, featuring visibility-aware telemetry polling, explicit `Recorded Demo` mode strictly populated from frozen artifacts, and safe React escaping.

## 4. Phase 7 Release & Optimization Extensions (`v1.0.0-rc.1`)

- **Cross-Platform Launcher & Zero-Bypass Startup (`scripts/launch.py`)**: Replaces PowerShell policy bypass commands with a cross-platform Python launcher (`check`, `start`, `demo`, `stop`) managing tracked child PIDs and serving either live FastAPI + SPA or standalone `frontend/dist-demo`.
- **DirectTorch MiniLM & Margin-Gated Routing (`backend/embeddings/provider.py`, `backend/routing/live_policy.py`)**: Added `_DirectTorchMiniLM` avoiding blocked third-party regex binaries on locked-down hosts, plus `switching_aware_v2` (RAM/probability/delta-margin gated switching) and `small_first_same_retry` (zero-switch same-model retry) while keeping frozen `models/router/v1` bit-for-bit untouched.
- **Code-Split Frontend & Zero-Backend Static Demo (`frontend/vite.config.ts`, `frontend/vite.demo.config.ts`)**: Applied route-level `React.lazy` splitting and manual chunking (`react-vendor`, `charts-vendor`), cutting initial core JS from `751.49 kB` down to `229.88 kB` (`71.94 kB` gzip) and producing self-contained `frontend/dist-demo/` (`VITE_DEMO_ONLY=true`) for static portfolio hosting with zero `/api/v1/*` requests.
- **Reproducible Evaluation Tooling (`benchmarks/final_*.py`, `benchmarks/phase7_*.py`)**: Independent stratified `routemind_final_v7` corpus generator, paired McNemar/Wilson/bootstrap stats engine, embedding/cache/serving ablations, and 5 publication-grade PNG/JSON plot generators.
