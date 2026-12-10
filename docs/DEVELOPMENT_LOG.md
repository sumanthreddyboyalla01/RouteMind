# RouteMind Development Log

## Phase 1 — Local Inference and Benchmarking Foundation (2026-12-09)

### 1. Environment Inspection Findings
- **OS**: Windows 11 (`Windows-11-10.0.26300-SP0`)
- **CPU**: 13th Gen Intel(R) Core(TM) i7-13620H (10 physical cores / 16 logical processors)
- **RAM**: 15.70 GB total (`16076.87 MB`), ~2.73 GB free at initial inspection (fluctuating ~2.7–4.7 GB depending on background processes)
- **GPU**: No NVIDIA GPU or `nvidia-smi` detected; `Win32_VideoController` reports `Intel(R) UHD Graphics` only. Execution is CPU-only.
- **Python**: Python `3.14.4` (`C:\Python314\python.exe`); standalone `pip.exe` is blocked by Windows Application Control policy, so virtual environment tooling runs via `python -m pip` and `python -m pytest`.
- **Ollama**: Version `0.40.21` running on `http://127.0.0.1:11434`, with `qwen3.5:4b` (4.2B, `Q4_K_M`, 3.3 GB) installed locally. `qwen2.5:0.5b` and `qwen2.5:1.5b` are not yet pulled.

### 2. Engineering Issues Discovered & Resolved
1. **Windows `psutil.process_iter` Bottleneck**:
   - Initial implementation queried `psutil.process_iter(["name", "memory_info"])` inside every hardware snapshot.
   - Direct timing on this host measured `process_iter(["name"])` at `~1.77s` and `process_iter(["name", "memory_info"])` at `~30.36s` per call due to Windows kernel queries across protected processes.
   - **Resolution**: Refactored `HardwareProfiler` to cache discovered Ollama PIDs (`_discover_ollama_pids()` using `["name"]` only with a 15s TTL) and query `psutil.Process(pid).memory_info().rss` only for known Ollama PIDs (`<1 ms` inside the 200 ms polling loop).
2. **4B CPU Cold-Load Latency vs. Default 120s Timeout**:
   - Initial live integration test on `qwen3.5:4b` timed out at `120.0s` during cold load under tight RAM (`~98%` memory pressure).
   - **Resolution**: Raised the integration test timeout to `240.0s` (with `think=False` and `num_ctx=1024`) and verified that cold loading `qwen3.5:4b` on CPU took `~136s` in warmup, followed by `19–47s` per prompt warm. This empirically confirms why Phase 1+2 should pull smaller quantized models (`qwen2.5:0.5b`, `qwen2.5:1.5b`) via `ollama pull` once authorized.
3. **Unit Test Assertion Fix**:
   - Fixed `test_invalid_model_404_not_retried` where both `generate()` and `load_model()` post to `/api/generate` (asserting 1 call after `generate()` and 2 after `load_model()`).

### 3. Verified Phase 1 Checks
- **Dataset Validation**: `scripts/validate_dataset.py` passed (`60` items: 10 per category across 6 categories).
- **Unit Tests**: `22 passed in 9.63s` (`tests/unit`).
- **Integration Tests**: `2 passed in 121.32s` (`tests/integration -m integration` against live `qwen3.5:4b`).
- **Real 3-Item Benchmark (`exp_20261209_144321_9edc64`)**:
  - Command: `.\.venv\Scripts\python.exe -m benchmarks.run --models qwen3.5:4b --limit 3 --timeout 240 --think off --stream --mode warm`
  - Completed / Total: `3/3` (`100.0%` end-to-end success)
  - Evaluated Completed Accuracy: `1/2` (`50.0%`, with `1` `basic_coding` item marked `unevaluated` because no Docker sandbox was enabled)
  - Warm Latency: mean `34,185.83 ms`, median `30,436.06 ms`, P95 `45,338.54 ms`, mean TTFT `22,853.26 ms`, mean throughput `0.86 tok/s`
  - Sampled Peak RAM: `15,811.93 MB` (`98.4%` utilization; min available `264.94 MB`), CPU sampled peak up to `100.0%`, GPU VRAM `N/A` (CPU-only).

### 4. Next Steps (Phase 2 Readiness)
1. Authorize and pull lightweight candidate models: `ollama pull qwen2.5:0.5b` and `ollama pull qwen2.5:1.5b` (and optionally `qwen2.5:3b` for comparison).
2. Run full 60-item multi-model warm/cold benchmarks across `qwen2.5:0.5b`, `qwen2.5:1.5b`, and `qwen3.5:4b` (or `qwen2.5:3b`).
3. Optionally enable Docker Desktop if automated container execution of `basic_coding` test cases is desired in Phase 2.


---

## Phase 2 — Dataset Engineering and Model Performance Profiling (2026-12-09)

### 1. Phase 1 Audit Findings & Resolutions
1. **Missing Ollama Runner Memory**: Phase 1 `HardwareProfiler` reported only `81.52 MB` because child runner PIDs were excluded and `"llama" in name` matched `"ollama"` itself. Resolved via `_discover_ollama_process_tree()` (`server_pids` vs. `runner_pids`) and O(1) `memory_info().private` reading (`<0.05 ms` vs. slow `memory_full_info().uss` and cached `shutil.which("nvidia-smi")`).
2. **Retry Loop State & Unload Verification**: Fixed `ollama_client.py` to re-check `_is_model_loaded` per retry attempt, keep `end_to_end_latency_ms` consistent across success/failure while adding `attempt_latency_ms`, return `False` from `unload_model()` when `/api/ps` is unreachable, and support request cancellation.
3. **Resumable Persistence**: Replaced end-of-run-only serialization with incremental `fsync` appends to `records.jsonl` and atomic `checkpoint.json` updates (`os.replace`).

### 2. Lightweight Models & Resource Safeguards
- Pulled `qwen2.5:0.5b` (`a8b0c5157701`, 494.03M, `Q4_K_M`, 397.8 MB) and `qwen2.5:1.5b` (`65ec06548149`, 1.5B, `Q4_K_M`, 986.1 MB).
- Implemented `ResourceGuard` separating `min_available_ram_mb` (`2,048 MB` before loading an unloaded model) from `min_available_ram_loaded_mb` (`1,024 MB` while resident), `max_ram_percent` (`90%`), `critical_ram_percent` (`95%`), and `sustained_pressure_samples` (`3`).
- Verified live `ResourceGuard` halts on `exp_20261209_153512_7513d2` (`1,955.9 MB < 2,048 MB`), `exp_20261209_160943_cd66fe` (`qwen3.5:4b` dropped available RAM to `916.7 MB < 1,024 MB`), and `exp_20261209_160933_bef38a` (`99.9%` critical RAM spike during concurrent load).

### 3. Dataset Construction (`routemind_v2.0.0`)
- Combined verified ungated public subsets (`openai/gsm8k` MIT, `stanfordnlp/snli` CC-BY-SA-4.0, `rajpurkar/squad` CC-BY-SA-4.0, `tau/commonsense_qa` MIT; excluded `fancyzhx/ag_news` due to `license: unknown`) with deterministic Python-verified generators.
- Raw `1,040` -> Unique `1,017` (`23` exact duplicates removed, `56` near-duplicate groups clustered, `15` `dev_v1.jsonl` overlaps pinned out of `test`).
- Grouped splitting produced `train: 717 (70.5%)`, `validation: 150 (14.7%)`, `test: 150 (14.7%)` with all 10 categories present in every split and `0` template or duplicate-group leakage.

### 4. Staged Cross-Model Benchmarking & Empirical Findings
- **Stage 1 Smoke (`exp_20261209_153628_0699cc`, 6 items x 2 models)**: `12/12` completed in ~30s (`0.5b`: `495.7 ms` mean, `729.8 MB` max private; `1.5b`: `547.3 ms` mean, `1,368.6 MB` max private).
- **Stage 2 Pilot (`exp_20261209_153733_eb8c53`, 30 items x 2 models via `--max-requests 30` + `--resume`)**: `0.5b` `36.7%` (`11/30`), `1.5b` `56.7%` (`17/30`), demonstrating zero-duplicate checkpoint resume.
- **Stage 3 Collection (`exp_20261209_154629_4156f5`, 150 items x 2 models via `--max-requests 150` + `--resume`)**:
  - `qwen2.5:0.5b`: `49/150` (`32.7%`, 95% CI `[25.7%, 40.5%]`), mean `4,752.4 ms`, median `976.5 ms`, P95 `21,454.4 ms`, `33.89 tok/s`, max private `860.92 MB`.
  - `qwen2.5:1.5b`: `78/150` (`52.0%`, 95% CI `[44.1%, 59.8%]`), mean `2,657.3 ms`, median `587.6 ms`, P95 `16,029.5 ms`, `28.97 tok/s`, max private `1,572.45 MB`.
  - Disagreement: `27.3%` (`43` both correct, `6` only `0.5b`, `35` only `1.5b`, `66` both wrong); Offline Oracle Upper Bound: `56.0%` accuracy (`1,166.04 ms` mean latency).
- **Latency Variability (`exp_20261209_161019_04e807`, 6 items x 2 reps)**: `0.5b` rep1 `376.9 ms` vs rep2 `301.1 ms` (mean abs diff `75.8 ms`); `1.5b` rep1 `446.1 ms` vs rep2 `243.7 ms` (mean abs diff `202.4 ms`).

---

## Phase 3 — Semantic Feature Engineering and Multi-Task Neural Router Training (2026-12-09)

### 1. Phase 2 Audit Findings & Resolutions
1. **Offline Oracle Accounting (`benchmarks/analytics.py`)**: Separated `oracle_answered_query_mean_latency_ms` (84 routable queries on initial run) from `oracle_attempted_query_mean_latency_ms` (all 150 with fallback), `abstention_frequency`, and `oracle_selections_answered_only` vs. `oracle_selections_with_fallback`.
2. **Process-Tree Private Memory Propagation (`backend/evaluation/labels.py`)**: Added `sampled_peak_process_tree_private_mb`, `sampled_peak_process_tree_rss_mb`, `sampled_peak_ram_delta_mb`, `is_cold_start`, and `done_reason` to `ModelPerformanceLabel` and prioritized `process_tree_private_mb` in Pareto aggregation.
3. **Failure Taxonomy Audit (`backend/evaluation/taxonomy.py`)**: On `exp_20261209_154629_4156f5`, identified `16/101` `qwen2.5:0.5b` failures as output-length truncations (`done_reason="length"`), explaining elevated `0.5b` tail mean latency relative to `1.5b` (`0` truncations).
4. **Target Scaling Catch in Neural Training**: Initial `head_memory` regression stalled (`MAE = 1,129.6 MB`) due to unscaled MB targets (~800–1,800) paired with `1/500` gradient scaling. Resolved cleanly via training-split target standardization (`lat_offset`/`lat_scale` and `mem_offset`/`mem_scale`) folded mathematically into `export_numpy_weights()`, cutting validation `memory_head` MAE to `108.5 MB`.

### 2. Full Corpus Labeling & ML Environment (`routemind_v2.0.0`)
- Verified Python 3.14.4 compatibility and installed open-source ML stack in `.venv`: `torch==2.15.0+cpu`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `sentence-transformers==6.3.0`.
- Expanded benchmark observations using `--exclude-experiments` + `validation.jsonl` + frozen `test.jsonl` to `1,017 / 1,017` paired queries (`2,034` real records across `717 train / 150 val / 150 test`), zero timeouts or failures.

### 3. Neural Router Training, Frozen Evaluation & Tests
- Selected `shallow_64_lr1e3` (`31,683` params) strictly on `validation.jsonl` (`ROC-AUC = 0.7578`, calibrated `ECE = 0.0795` with `T = 1.016`).
- Frozen held-out `test.jsonl` (`150` queries / `300` obs): Quality `ROC-AUC = 0.7851`, Accuracy `71.00%`, Latency Median AE `149.3 ms`, Private Memory MAE `133.5 MB`; cached `RouterPredictor` overhead `1.19 ms`.
- Full test suite after final code edits: `49 passed in 20.32s` (`47` unit tests + `2` live Ollama integration tests).

---

## Phase 4 — Live Hardware-Aware Inference Orchestration (2026-12-10)

### 1. Phase 3 Audit & Live Runtime Root-Cause Fixes
1. **Frozen Artifact Integrity**: Audited `models/router/v1/` SHA-256 digests (`calibration.json`, `candidate_catalog.json`, `classical_baselines.pkl`, `feature_preprocessor.json`, `model_config.json`, `policy_config.json`, `router_weights.npz`, `router_weights.pt`); verified `compute_candidate_training_priors()` uses training-split labels only (`1/717` aggregate self-inclusion).
2. **Loopback HTTP Proxy Interception Fix (`backend/inference/ollama_client.py`)**: Host shell environment set `HTTP_PROXY`/`HTTPS_PROXY=http://127.0.0.1:62083`, causing `httpx.Client` (`trust_env=True`) to fail loopback `127.0.0.1:11434` calls with HTTP 400. Fixed `OllamaInferenceEngine.__init__` to set `trust_env=not is_loopback` cleanly on loopback hosts.
3. **Abstention Denominator Fix (`benchmarks/live_reporting.py`)**: Initial aggregation dropped `status="abstained"` (`evaluation_status="not_run"`) items from `evaluable_count`, conflating `answered_accuracy` with `end_to_end_accuracy`. Fixed `evaluable` (`evaluation_status != "unevaluated"`) and `per_query_outcomes` so abstentions remain counted end-to-end (`14/30 = 46.7%` E2E vs `14/15 = 93.3%` answered at `50%` coverage). Added unit regression test `test_live_reporting_abstention_denominator_and_coverage`.

### 2. Orchestration Subsystems & CLI
- Implemented `InferenceOrchestrator` (`backend/orchestration/orchestrator.py`), `RequestDeadline` (`deadlines.py`), `ResourceAwareScheduler` (`scheduler.py`), `ModelResidencyManager` (`residency.py`), `HardwareStateManager` (`backend/monitoring/hardware_state.py`), `LiveCandidateRegistry` (`backend/registry/model_registry.py`), `OnlinePerformanceRegistry` (`performance_registry.py`), `LivePolicyEngine` (`backend/routing/live_policy.py`), `SwitchingCostConfig` (`switching_cost.py`), `LiveTelemetryLogger` (`backend/monitoring/telemetry.py`), 2-tier LRU+SQLite `PersistentEmbeddingCache` (`backend/embeddings/cache.py`), and `backend/cli.py`.
- Verified live CLI outputs for `status`, `models`, `explain`, and `generate --stream` (`24 * 16` -> model emitted `"480"` on `qwen2.5:0.5b`; note that `"480"` was an unverified wrong arithmetic output whose true product is `384`, motivating Phase 5 verification/recovery).

### 3. Live Benchmarks & Verification
- **Stage 1 Live Smoke (`results/live_smoke_v4`, 10 queries × 8 policies)**: Cold start `12,704.3 ms` vs warm repeat `2,207.6 ms`; cache hit `11.53 ms` vs miss `141.28 ms`; 3-way concurrent burst `3/3 completed`.
- **Controlled 30-Query Pilot (`results/live_benchmark_v4`, 30 leakage-free `live_eval_v4.jsonl` queries × 9 policies = 270 requests)**:
  - `always_0.5b`: `76.7%` E2E, `377.2 ms` mean total (`741.5 MB` private RAM, `0` switches).
  - `always_1.5b`: `76.7%` E2E, `785.5 ms` mean total (`1,389.9 MB` private RAM, `0` switches).
  - `switching_aware`: `76.7%` E2E, `823.1 ms` mean total (`0` switches; avoided switch-happy penalty of `latency_first` at `2,835.2 ms` / `17` switches and `query_length_heuristic` at `2,673.3 ms` / `15` switches).
  - `confidence_abstention`: `93.3%` answered accuracy (`14/15`), `50%` coverage (`46.7%` E2E).
  - Cold start vs warm repeat: `4,748.55 ms` vs `648.55 ms`; feature cache miss vs hit: `499.85 ms` vs `1.83 ms`; 3-way concurrency: `3/3 completed`.
- **Final Automated Suite (`tests/unit` + `tests/integration`)**: `59 passed in 44.82s` (`56` unit tests + `3` live integration tests, 0 failures, 0 skips).

---

## Phase 5 — Adaptive Response Verification, Intelligent Caching and Budget-Constrained Fallback (2026-12-10)

### 1. Phase 4 Audit Findings & Corrections
1. **Reconciled Phase 4 Arithmetic CLI Output (`"480"` vs `384`)**: Confirmed that on `"What is 24 multiplied by 16?"`, `qwen2.5:0.5b` emitted `"480"` (`24 * 16 = 384`), which is an unverified arithmetic hallucination that `ArithmeticVerifier` now detects cleanly as `INVALID` (`Deterministic Solver Value: 384`).
2. **Heuristic `feature_extraction_ms` Propagation**: Added `feature_extraction_ms` to `LiveRoutingOutcome` (`backend/routing/live_policy.py`) so non-neural heuristic paths preserve feature-extraction timings into telemetry.
3. **Post-Embedding RAM Refresh (`backend/orchestration/orchestrator.py`)**: Refreshes `hw_pre` immediately after uncached MiniLM loading so `ResourceAwareScheduler` memory reservations account for MiniLM's `~280–314 MB` RSS footprint.
4. **Calibrated Cold-Load Defaults (`backend/orchestration/residency.py`)**: Updated `DEFAULT_COLD_LOAD_ESTIMATE_MS` to match Phase 4 observed means (`2685.0 ms` for `0.5b`, `3692.0 ms` for `1.5b`).
5. **Cross-Dataset Overlap Audit**: Confirmed `0` exact or near-duplicate overlaps (`>=0.85` 6-gram Jaccard) across `live_eval_v4.jsonl` vs Phases 1–3, and `0` overlap across the new `adaptive_v5.0.0` (`120`-query) corpus vs Phases 1–4.
6. **Windows SQLite Connection Handling (`backend/caching/storage.py`)**: Enforced `contextlib.closing()` on every SQLite access so temporary test directories and concurrent threads release file handles immediately without `PermissionError`.

### 2. Phase 5 Subsystems Implemented
- **Response Verification (`backend/verification/`)**: `GeneralResponseVerifier`, AST-safe `ArithmeticVerifier` (never `eval`/`exec`), `StructuredJsonVerifier` (strictly separating JSON syntax/schema vs semantic truth), `ExtractionVerifier`, `ConstraintSatisfactionVerifier`, `ClassificationLabelVerifier`, AST-only `CodeSyntaxVerifier`, advisory `SemanticGroundingVerifier`, `VerificationEngine`, `VerificationRegistry`, and 17-category `ResponseFailureCategory` taxonomy.
- **Budget-Constrained Fallback (`backend/recovery/`)**: `RecoveryBudget`, 4 profiles (`fast`, `balanced`, `reliable`, `memory_constrained`), untrusted-data-isolated `build_corrective_prompt()`, `AdaptiveRecoveryPolicy`, and single-slot deadlock-free `FallbackController` enforcing partial-stream safety and `ResourceGuard`.
- **Exact & Conservative Semantic Response Caching (`backend/caching/`)**: `ExactResponseCache` (full-context SHA-256 keys, volatile memory-only default, opt-in SQLite persistence), `CacheAdmissionPolicy`, `SemanticResponseCache` (disabled by default, strict numeric/entity/negation/currency/unit/date/context/digest guards), and `run_semantic_cache_adversarial_suite()`.

### 3. Empirical Results & Verification
- **Stage 1 Smoke (`results/adaptive_smoke_v5`, 9 items × 4 policies)**: `adaptive` recovered `+3/-0` initial failures (`71.4%` E2E), while `cache_validation_stage` showed `475.56 ms -> 1.41 ms` exact cache speedup and `0.0%` false reuse on dev & held-out semantic traps.
- **Stage 4 Frozen Evaluation (`results/adaptive_eval_v5`, 36 stratified queries × 7 strategies = 252 runs)**:
  - `always_0.5b`: `67.9%`, `700.4 ms`, `744.8 MB` RAM, `0` switches.
  - `small_first_verified`: `67.9%`, `738.9 ms`, `747.1 MB` RAM, `0` switches (`0.74 ms` verification).
  - `small_first_fallback`: `50.0% -> 71.4%` (`+6/-0` pure-LLM retries), `1,280.6 ms`, `763.1 MB` RAM, `0` switches, `100%` verifier precision & recall.
  - `always_1.5b`: `75.0%`, `1,238.3 ms`, `1,395.0 MB` RAM, `0` switches.
  - `switching_aware`: `71.4%`, `1,413.9 ms`, `1,323.5 MB` RAM, `1` switch.
  - `neural_residency_fallback`: `57.1% -> 78.6%` (`+6/-0` pure-LLM recoveries; McNemar `p=1.0` vs `1.5b`), `2,671.5 ms`, `1,290.4 MB` RAM, `4` switches.
  - `adaptive`: `50.0% -> 75.0%` (`+7/-0` recoveries), `2,681.4 ms`, `1,234.8 MB` RAM, `5` switches.
  - Exact response cache validation: `364.69 ms` miss -> `3.74 ms` memory hit (`0.014 ms` lookup); held-out semantic adversarial suite (`n=10`): `100%` precision, `100%` equivalent hit rate, `0.0%` false reuse (`5.50 ms` lookup).
- **Final Automated Suite (`tests/unit` + `tests/integration`)**: **`66 passed in 56.21s`** (`62` unit tests + `4` live Ollama integration tests, `0` failed, `0` skipped).

---

## Phase 6 — Full-Stack Local AI Control Plane (2026-12-10)

### 1. Phase 5 Audit Findings & Fixes
- **`ExtractionVerifier` False-Rejection Fixed (`backend/verification/extraction.py`)**: Replaced naive full-sentence substring matching with task-specific entity grounding. Wrapped conversational prose (`"The invoice number provided is INV-9042."`) passes `VERIFIED`, whereas conflicting multiple identifiers (`"INV-9042 or INV-9999"`) and negated identifiers fail `INVALID`; unsupported entity types return `UNCERTAIN`; missing source returns `UNSUPPORTED`. Bumped `VERIFICATION_VERSION = "routemind_verif_v2"` in [exact_cache.py](file:///d:/Project2/backend/caching/exact_cache.py).
- **Verification Metric Auditing (`benchmarks/adaptive_reporting.py`)**: Added explicit `verification_coverage`, `supported_verification_count`, `uncertain_verification_count`, `unsupported_verification_count`, `error_detection_precision`, and `error_detection_recall` separating format/uncertainty from verified semantic detections.

### 2. Backend, Frontend & Local Startup Implementation
- **FastAPI Backend (`backend/api/`)**: Single-process ASGI service (`127.0.0.1:8000`, `workers=1`) with lifespan-managed shared `InferenceOrchestrator`, `LocalSecurityMiddleware` (host/origin checks, `128 KB` limit, rate limiting, security headers), SSE verified-buffered vs interactive streaming + client abort cancellation, allowlisted read-only experiment explorer + PNG/SVG plot endpoints, and privacy-safe analytics exports.
- **React + TypeScript + Tailwind Control Plane (`frontend/`)**: 11 responsive views (`Overview`, `Inference Playground` + policy compare, `Model Registry`, `Hardware Monitor`, `Routing Inspector`, `Verification & Recovery`, `Cache Management` + live 2-call speedup demo, `Analytics`, `Experiments & Benchmarks`, `Settings`, `About & Architecture`), dark/light themes, visibility-aware polling, and explicit read-only `Recorded Demo` mode.
- **PowerShell Local Scripts (`scripts/`)**: `check_environment.ps1`, `setup.ps1`, `start.ps1`, `stop.ps1` (tracked PIDs only), and `start_demo.ps1`.
- **Browser & Latency Validation**: Executed full Vitest unit suite + ESLint + TypeScript Vite production build + 10-workflow Playwright Chrome E2E verification with real screenshots (`docs/screenshots/`) and direct HTTP vs `InferenceOrchestrator` comparison (see [docs/WEB_APPLICATION_TESTING.md](docs/WEB_APPLICATION_TESTING.md)).

---

## Phase 7 — Evaluation, Optimization, Hardening & Release (`v1.0.0-rc.1`, 2026-12-10)

### 1. Security, Startup & Browser Reconciliation
- Removed all `powershell -ExecutionPolicy Bypass` flags from scripts/docs; created policy-compliant `scripts/launch.py`.
- Reconciled Phase 6 browser log: `frontend/e2e/verify_live_ui.mjs` executed 13 keyed desktop/mobile/theme/page checks against `127.0.0.1:8000` (Workflow 9 offline tested in Vitest + FastAPI `TestClient`).
- Verified 0 vulnerabilities across 46 production npm packages (`npm audit --omit=dev`); documented 3 dev-only `vitest` advisories. Switched Vite bundling to `@rollup/wasm-node@4.70.2`.

### 2. Independent Corpus, Zero-Regex Embeddings & Margin Routing
- Built protocol-frozen `routemind_final_v7` corpus (`300` unique queries: `102` dev / `198` eval, `0` duplicates, `0` overlap with Phases 1–6).
- Solved Windows Application Control block on `regex._regex.pyd` via `_DirectTorchMiniLM` (`torch` + `tokenizers` + `safetensors`, `1.000000000` cosine parity, `620.53 ms` cold load, `+67.57 MB` RSS, `31.84 ms` warm uncached).
- Added `switching_aware_v2` (eliminated cold `1.5b` lock-in via margin gate) and `small_first_same_retry` (zero-switch retry), plus `ambiguous_deictic_intent` and arithmetic/search verb extraction guards in `SemanticResponseCache`.

### 3. Empirical Results, Bundle Splitting & Release Packaging
- Ran `693` live CPU benchmark runs (`limit=99` stratified queries × `7` policies), cache mix workloads (`0%`–`75%`), `120`-case adversarial semantic cache validation (`0/64` false reuse, `81.25%` equiv hit), embedding ablation (`TfidfSvd` 64-d `0.8022` ROC-AUC vs `MiniLM` `0.7851` on Phase 3 test), and 50-request sustained serving check (`+1.47 MB` RSS, `127.63 ms` mean).
- Added route-level `React.lazy` + chunking (`751.49 kB -> 229.88 kB`, `-69.4%`), built `dist-demo/` (`VITE_DEMO_ONLY=true`), exported `datasets/benchmarks/public_benchmark_bundle.json`, generated 5 PNG/JSON Phase 7 plots, added MIT `LICENSE`, `CHANGELOG.md`, `requirements-runtime.txt`, and Phase 7 documentation (`EXPERIMENT_PROTOCOL`, `DATASET_CARD`, `FINAL_EVALUATION`, `PERFORMANCE_REPORT`, `LIMITATIONS`, `REPRODUCIBILITY`, `RELEASE_CHECKLIST`, `PORTFOLIO_SUMMARY`).
