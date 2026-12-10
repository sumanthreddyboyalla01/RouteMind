# RouteMind Model Card — Multi-Task Neural Router (`models/router/v1`)

## 1. Model Details

- **Model Identifier**: `routemind-multitask-mlp-v1` (`models/router/v1`)
- **Architecture**: Candidate-conditioned Multi-Task MLP (`proj=64 -> LayerNorm -> GELU -> Dropout(0.1) -> hidden=64 -> GELU -> Dropout(0.1) -> {quality_logit, log_latency, private_memory_mb}`), selected over 4 candidate topologies strictly on validation metrics (`shallow_64_lr1e3`).
- **Trainable Parameters**: `31,683` (`total_parameters: 31,683`).
- **Input Dimensionality**: `424` strictly pre-inference features:
  - `lexical` (19): prompt surface, structural, arithmetic, code, JSON, constraint indicators.
  - `semantic` (384): `sentence-transformers/all-MiniLM-L6-v2` (`all-MiniLM-L6-v2_v1`, L2-normalized CPU embeddings).
  - `hardware` (10): pre-inference RAM/CPU/core/GPU-availability + `num_ctx` and `max_output_tokens`.
  - `candidate` (11): static model metadata + training-only historical performance priors.
- **Confidence Calibration**: Validation-fitted scalar `TemperatureScaler` (`T = 1.016`, `n = 300`).
- **Supported Candidate Pool**: `qwen2.5:0.5b` (`Q4_K_M`, 494.03M) and `qwen2.5:1.5b` (`Q4_K_M`, 1.5B).
- **Serving Format**: Portable compressed NumPy (`router_weights.npz`) + PyTorch state dict (`router_weights.pt`) + JSON feature preprocessor/policy configs + SHA-256 checksum manifest (`metadata.json`). (`router.onnx` deferred because optional `onnxscript` package is absent.)

## 2. Intended Use & Constraints

- **Primary Use**: Offline research and local model-selection estimation over candidate open-weight Ollama models under explicit `ResourceGuard` safety budgets.
- **Out-of-Scope / Limitations**:
  1. **Single-Hardware Provenance**: Trained and evaluated exclusively on one Windows 11 Intel Core i7-13620H CPU-only host (15.70 GB RAM, no CUDA GPU). Does **not** generalize to GPU hardware or unseen hardware configurations (`hardware` feature group had near-zero variance during data collection).
  2. **Dataset Scope**: `routemind_v2.0.0` covers 1,017 bounded verifiable benchmark prompts (`max_tokens` 16–128, `num_ctx=1024`, `temperature=0.0`); not a benchmark of open-ended chat or creative writing.
  3. **Safety Boundary**: `RoutingPolicy` never overrides deterministic `ResourceGuard` checks with neural memory predictions.
  4. **Confidence Calibration Uncertainty**: Calibrated on `n = 300` validation observations (`150` queries x 2 candidates). Calibrated probability does not guarantee task correctness; abstention covers low-confidence queries at the cost of reduced coverage.

## 3. Quantitative Evaluation Summary (Frozen Held-Out Test, `n = 300` Observations / `150` Queries)

| Metric | Validation (`n=300`) | Frozen Held-Out Test (`n=300`) |
| --- | ---: | ---: |
| **Quality ROC-AUC** | `0.7578` | `0.7851` |
| **Quality PR-AUC** | `0.7836` | `0.7520` |
| **Quality Accuracy / F1** | `69.33%` / `0.7125` | `71.00%` / `0.6969` |
| **Brier Score / NLL (Raw)** | `0.2003` / `0.5871` | `0.1885` / `0.5554` |
| **ECE (Raw -> Temp-Scaled)** | `0.0781 -> 0.0795` | `0.0921 -> 0.1004` |
| **Latency MAE / Median AE** | `203.9 ms` / `90.5 ms` | `658.5 ms` / `149.3 ms` |
| **Memory MAE / High-P75 MAE** | `108.5 MB` / `95.9 MB` | `133.5 MB` / `99.4 MB` |

## 4. Runtime Overhead

- **Cached Embedding Routing (`RouterPredictor.predict`, NumPy MLP + policy + guard)**: `1.28 ms` mean on validation (`n=30`), `1.19 ms` mean on held-out test (`n=30`).
- **Uncached `all-MiniLM-L6-v2` CPU Encoding**: `220.6 ms` mean per query (`+280.9 MB` to `+314.3 MB` Python RSS while MiniLM weights remain resident). Lightweight `TfidfSvd` (64-d) provides an `11,203`-parameter alternative without transformer memory overhead (`ROC-AUC = 0.7254`, `58.0%` val accuracy).

## 5. Phase 4 Live Orchestration Behavior

- **Frozen Integrity Verification**: `models/router/v1/` remains frozen and unchanged from Phase 3. `verify_router_bundle_integrity()` verifies SHA-256 checksums of all weights, preprocessor configs, calibration scalars, and catalogs at startup alongside live Ollama candidate digest checks.
- **Switching-Cost Sensitivity**: In live 30-query benchmarking (`results/live_benchmark_v4`), `switching_aware` prevented expensive model switches (`0` switches, `823.1 ms` mean latency, `76.7%` E2E accuracy) compared to switch-heavy policies (`latency_first`: `17` switches -> `2835.2 ms` mean total latency; `query_length_heuristic`: `15` switches -> `2673.3 ms`), while `always_0.5b` achieved identical `76.7%` accuracy on that 30-query sample at `377.2 ms` and `741.5 MB` private RAM.
- **Abstention Trade-Off**: `confidence_abstention` achieved `93.3%` (`14/15`) answered accuracy on `live_eval_v4` while abstaining on `50%` of requests (`46.7%` E2E accuracy, `p=0.0039` worse end-to-end than `always_1.5b`). Live abstention therefore requires Phase 5 fallback/verification rather than bare client abstention.

## 6. Phase 5 Verification, Recovery & Cache Interaction

- **No Router Retraining / Frozen Protection**: `models/router/v1/` remains untouched. Phase 5 overlays deterministic verification (`backend/verification/`), shared-budget recovery (`backend/recovery/`), and opt-in caching (`backend/caching/`) on top of router predictions without altering frozen neural weights.
- **Empirical Phase 5 Trade-Off**: On `results/adaptive_eval_v5` (`36` queries), combining switching-aware routing with verification and bounded fallback (`neural_residency_fallback`) lifted pure-LLM accuracy from `57.1%` initial to `78.6%` (`+6/-0` recovered), while `small_first_fallback` lifted `0.5b` from `50.0%` to `71.4%` (`+6/-0` recovered) with `0` switches and `763.1 MB` mean private RAM.

## 7. Phase 7 Margin Optimization & Embedding Ablation (`TfidfSvd` 64-d vs DirectTorch MiniLM)

- **Frozen `v1` Weights Preserved**: `models/router/v1/` remains frozen bit-for-bit. Two Phase 7 runtime improvements sit outside frozen neural weights:
  - `_DirectTorchMiniLM` (`backend/embeddings/provider.py`): Direct `torch` + `tokenizers` + `safetensors` inference achieving cosine parity `1.000000000` (max diff `5.96e-08`) with `sentence-transformers` without triggering Windows Application Control blocks on `regex._regex.pyd`. Cold load overhead is `620.53 ms` and `+67.57 MB` RSS; warm uncached encoding averages `31.84 ms` (`P95 34.73 ms`).
  - `switching_aware_v2` & `small_first_same_retry` (`backend/routing/live_policy.py`): Margin-gated switching hysteresis eliminates permanent cold `1.5b` lock-in when `ram_available_mb < 6000`, `p_05b >= 0.55`, or predicted probability delta falls below threshold (`0.08` cold / `0.14` warm on `0.5b`).
- **Exploratory Offline Embedding Ablation (`results/phase7_embedding_ablation.json`)**: On the previously evaluated 150-query (`300`-observation) Phase 3 held-out test set (**exploratory split reuse**), retraining an experimental `TfidfSvd` (64-d, `11,203` params) MLP achieved higher quality ROC-AUC (`0.8022` vs `0.7851`) and lower ECE (`0.0716` vs `0.1004`) and memory MAE (`96.32 MB` vs `133.48 MB`) than the frozen `v1` MiniLM MLP (`424`-d, `31,683` params), while lexical+hardware-only features (`40`-d, `7,107` params) achieved `0.8010` ROC-AUC — showing that candidate metadata and lexical structure carry most offline discriminative signal on structured prompts.
- **Honest Phase 7 Live Outcome (`results/phase7_final_eval/summary.json`)**: Across `99` stratified `routemind_final_v7` queries (`90` objective, `693` paired live CPU runs), `always_1.5b` scored `38.9%` vs `neural_residency_fallback` (`28.9%`, `CI [−17.8, −2.2] pp`) and `switching_aware_v2` (`17.8%`, `CI [−31.1, −11.1] pp`, `-659 MB` RAM vs `1.5b`), **not establishing** pre-registered H3 (`>= -5.0 pp` non-inferiority margin) on multi-step arithmetic/coding workloads where small models cannot recover reasoning structure via retry alone.
