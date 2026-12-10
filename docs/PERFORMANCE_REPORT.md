# RouteMind Phase 7 Performance & Systems Engineering Report

## 1. Embedding & Router Architecture Ablation (Task J — Exploratory Split Reuse)

Evaluated **exploratorily** on the previously observed Phase 3 held-out test split (`150` queries / `300` paired observations) using [phase7_embedding_ablation.py](file:///d:/Project2/benchmarks/phase7_embedding_ablation.py) without modifying frozen `models/router/v1/` (reused test split, not fresh unseen generalization):

| Architecture | Features | MLP Params | Test ROC-AUC | Test PR-AUC | Test Accuracy | Calibrated ECE | Lat Med AE | Mem MAE | Uncached Encode Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1_minilm_384_mlp` (frozen Phase 3) | `424` | `31,683` | `0.7851` | `0.7520` | `71.0%` | `0.1004` | `149.30 ms` | `133.48 MB` | `31.84 ms` (`620.5 ms` cold, `+67.6 MB` RSS via DirectTorchMiniLM) |
| **`tfidf_svd_64_mlp` (Phase 7 ablation)** | `104` | `11,203` | **`0.8022`** | `0.7619` | **`73.3%`** | **`0.0716`** | `143.86 ms` | **`96.32 MB`** | **`2.56 ms`** (`800 ms` train fit, `~0 MB` transformers RAM) |
| **`lexical_hardware_candidate_only_mlp`** | `40` | `7,107` | `0.8010` | **`0.7764`** | `73.0%` | `0.0785` | **`142.86 ms`** | `107.67 MB` | **`0.084 ms`** (no embedding cache needed) |

**Micro-Benchmarks**:
- Memory LRU embedding cache lookup mean: `0.039 ms` (`P95 = 0.092 ms`)
- SQLite embedding cache lookup mean: `2.145 ms` (`P95 = 2.316 ms`)
- Cached `v1` NumPy Router inference + guard mean: `1.487 ms` (`P95 = 1.903 ms`)
- `HardwareStateManager.get_state(force_refresh=True)` mean: `295.45 ms` (mitigated via `2.0s` TTL cache)

**Key Takeaway**: On structured local task pools (`0.5B` vs `1.5B`), `TfidfSvd` (`64-d`) and pure `Lexical+Hardware+Candidate` models beat heavy `384-d` MiniLM MLPs cleanly while cutting memory footprint and uncached encoding latency dramatically.

---

## 2. Cache Workloads & Adversarial Reliability (Tasks H & I)

- **Exact Mix Scaling (`results/phase7_cache_workloads.json`, `n=16` per mix on `0.5B`)**:
  - `0%` repeats: `0/16` hits, mean `272.20 ms` (`P95 317.60 ms`)
  - `25%` repeats: `4/16` hits, mean `206.01 ms` (`mean_miss=274.36 ms`, `mean_hit=0.987 ms`)
  - `50%` repeats: `8/16` hits, mean `118.45 ms` (`mean_miss=235.99 ms`, `mean_hit=0.905 ms`)
  - `75%` repeats: `12/16` hits, mean `76.01 ms` (`median=0.99 ms`, `mean_hit=0.932 ms`)
  - *Admission Safeguard*: When multi-step arithmetic failed `ArithmeticVerifier` (`INVALID`), `CacheAdmissionPolicy` refused entry (`0` poisoned hits).
- **Expanded Adversarial Semantic Cache Validation (`results/phase7_cache_adversarial.json`)**:
  - **Dev threshold selection (`n=40`)**: `threshold=0.78` yielded `62.5%` eq hit rate (`5/8`), `0.0%` false reuse (`0/32`, `CI [0.0, 0.1072]`).
  - **Independent Eval (`n=80`, `16` equiv + `64` traps across 16 trap classes)**: `equivalent_hit_rate = 81.25%` (`13/16`, `CI [0.5699, 0.9341]`), `false_reuse_rate = 0.0%` (`0/64`, **`95% CI [0.0, 0.0566]`**), `precision = 100%`, `mean_lookup = 3.57 ms` (`P95 = 5.67 ms`). Semantic cache remains **DISABLED by default** because a zero observed error rate over 64 traps still allows up to `5.66%` upper-bound error risk.

---

## 3. Web API & Live Serving Performance (Tasks L & Q)

Measured via [benchmarks/final_runner.py](file:///d:/Project2/benchmarks/final_runner.py) (`--stage serving`, saved in `results/phase7_serving_benchmark.json`):
- **FastAPI Lifespan Startup**: `462.64 ms` (`TestClient` warm init)
- **Warmed Endpoint Latencies (`n=15` each)**:
  - `GET /api/v1/health`: `73.46 ms` mean (`P95 78.36 ms`)
  - `GET /api/v1/hardware`: `7.60 ms` mean (`P95 8.61 ms`)
  - `GET /api/v1/models`: `66.76 ms` mean (`P95 82.92 ms`)
  - `GET /api/v1/policies`: `2.00 ms` mean, `/cache/status`: `2.71 ms`, `/experiments/phase5_adaptive_eval`: `2.56 ms`
  - `POST /api/v1/inference/explain` (10 uncached queries): `163.79 ms` mean
- **Concurrency Bursts (Single-Worker CPU Scheduler)**:
  - `2` concurrent requests: `2/2` completed in `404.83 ms`, mean queue wait `77.98 ms` (`max 155.90 ms`)
  - `4` concurrent requests: `4/4` completed in `736.44 ms`, mean queue wait `134.36 ms` (`max 254.92 ms`)
- **Sustained 50-Request Sequence**: **`50/50` completed, `0` errors**, `mean = 127.63 ms`, `P95 = 372.87 ms`, RSS growth only **`+1.47 MB`** (`387.29 -> 388.75 MB`).

---

## 4. Frontend Production Bundle Optimization (Task P)

- **Before (Phase 6 Monolith `index-*.js`)**: `751.49 kB` raw (`210.54 kB` gzip).
- **After (Phase 7 React `lazy()` + Rollup `manualChunks` using WASM `@rollup/wasm-node`)**:
  - Core entry `index.js`: **`229.88 kB`** raw (**`71.94 kB`** gzip) -> **`-69.4%` raw / `-65.8%` gzip** initial JS download!
  - Lazy Vendor Chunks: `vendor_charts` (Recharts `411.62 kB` / `112.47 kB` gzip loaded only when chart pages mount), `vendor_icons` (`19.90 kB` / `6.11 kB` gzip).
  - Lazy Route Chunks: `2.53 kB` – `17.13 kB` raw (`0.79 kB` – `4.94 kB` gzip per page).
  - Dedicated Static Portfolio Build (`dist-demo/`): entry `226.73 kB` (`70.74 kB` gzip), zero localhost fetches.
