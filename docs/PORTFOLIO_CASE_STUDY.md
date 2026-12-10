# RouteMind — Engineering Portfolio Case Study

## 1. Problem
Running large local language models (`4B+` parameters) on consumer CPU hardware triggers severe latency spikes and RAM saturation, whereas always choosing tiny quantized models (`0.5B`) degrades accuracy on multi-step arithmetic, JSON formatting, and extraction.

## 2. Motivation
Naive LLM routing systems assume cloud API endpoints where switching between models carries near-zero state cost. On a local `16 GB` laptop (`Intel Core i7-13620H`, CPU-only Ollama `0.40.21`), unloading `qwen2.5:0.5b` and loading `qwen2.5:1.5b` incurs **`2.7–3.7 seconds`** of cold residency penalty plus volatile RAM churn. Building a real inference optimizer meant optimizing **end-to-end system utility** under live memory constraints—and measuring honestly when routing fails to beat static baselines.

## 3. Architecture
RouteMind executes a 10-stage local pipeline: HTTP/SSE validation (`128 KB` cap) → monotonic `RequestDeadline` initialization → SHA-256 `ExactResponseCache` lookup → `HardwareStateManager` & `ResourceGuard` check → pre-inference feature extraction (`424`-d via `_DirectTorchMiniLM` + hash cache) → NumPy `NumpyMultiTaskMLP` prediction → residency/margin policy (`switching_aware_v2`, `neural_residency_fallback`, `small_first_same_retry`) → `ResourceAwareScheduler` lease → local Ollama execution → deterministic `VerificationEngine` + bounded `FallbackController` recovery → `CacheAdmissionPolicy` & sanitized telemetry.

## 4. Engineering Constraints
- **₹0 Budget & Local-Only Execution**: Zero commercial LLM APIs, paid vector DBs, or paid hosting.
- **OS & Hardware Realism**: `15.70 GB` RAM CPU-only host where `qwen3.5:4b` hit `98.4%` RAM and `34.2s` latency in Phase 1 (excluded by default via `HTTP 403`), and Windows Application Control blocked standalone `pip.exe`, native Rollup binaries, and `regex._regex.pyd` (`transformers`). Solved cleanly without disabling OS controls using `python -m pip`, `@rollup/wasm-node`, and custom zero-`regex` `_DirectTorchMiniLM` (`1.000000000` cosine parity).

## 5. Custom ML Model
- `models/router/v1/`: `31,683`-parameter PyTorch MLP trained with candidate-conditioned shared trunk (`424 → 64`) and masked three-head objectives (calibrated correctness BCE, log-latency Huber, private-RAM Huber).
- Exported to `117 KB` NumPy (`allow_pickle=False`) for `1.19–1.49 ms` cached inference. On unseen `150` Phase 3 test queries (`300` rows), achieved candidate correctness `ROC-AUC = 0.7851`, accuracy `71.0%`, latency MedAE `149.3 ms`, RAM MAE `133.5 MB`.

## 6. Dataset & Training
- Phase 2–3 corpus `routemind_v2.0.0`: `1,017` grouped unique queries (`717` train / `150` val / `150` test, `2,034` real Ollama observations) combining synthetic generators (`MIT`) with `GSM8K` (`MIT`), `CommonsenseQA` (`MIT`), `SQuAD`, and `SNLI` (`CC-BY-SA-4.0`). Template-family grouped splitting enforced zero cross-split leakage; all standardizers and empirical priors fit strictly on `train`.
- Phase 7 independent corpus `routemind_final_v7`: `300` fresh synthetic queries (`102` dev / `198` eval, zero overlap with Phases 1–6).

## 7. Inference Infrastructure
Single-worker FastAPI server (`127.0.0.1:8000`) wrapping one lifespan-managed `InferenceOrchestrator`, preventing multi-worker Ollama thrashing. Enforces DNS-rebinding `Host` checks, `Origin` allowlists, verified-buffered vs interactive SSE streaming (`AbortController` cancellation cleanup), and React 19 + TypeScript 11-page control console.

## 8. Major Technical Challenges
1. **Cold `1.5B` Policy Collapse**: In `switching_aware` v1, static switching penalty delta was smaller than `1.5B`'s typical `+0.15` predicted probability lead, locking `1.5B` from Query 1. Fixed in `switching_aware_v2` via explicit probability margin & RAM gating (`p_05b >= 0.55` or `delta_p < 0.08`/`0.14`).
2. **Prose Wrapping Breaking Extraction Grounding**: Fixed in `routemind_verif_v2` by extracting domain entity IDs safely while rejecting conflicting/negated IDs.
3. **Host OS Restrictions**: Resolved `regex._regex.pyd` block via `_DirectTorchMiniLM` and native bundler block via `@rollup/wasm-node`.

## 9. Performance Experiments
Across the stratified `99`-query Phase 7 subset (`90` objective items × `7` strategies = `693` live CPU runs):
- 3D Pareto frontier retained 5 distinct non-dominated operating points: `always_0.5b` (`10.0%`, `628.7 ms`, `773.4 MB`), `small_first_same_retry` (`15.6%`, `937.4 ms`, `783.7 MB`, `0` switches, `+8/0` recoveries), `switching_aware_v2` (`17.8%`, `1,517.0 ms`, `794.5 MB`, `-45.3%` RAM vs `1.5B`), `neural_residency_fallback` (`28.9%`, `2,848.3 ms`, `1,258.5 MB`, `+18.9 pp` / `p_holm=0.0003` vs `0.5B`), and `always_1.5b` (`38.9%`, `1,342.0 ms`, `1,453.7 MB`).
- Repeat caching scaled mean latency `-72.1%` (`272.20 → 76.01 ms`, `75%` repeats); FastAPI served `50/50` requests at `127.63 ms` mean (`+1.47 MB` RSS drift).

## 10. Negative Experimental Results
- **H3 Non-Inferiority Margin (`Δ ≥ −5.0 pp`) Failed**: Static `1.5B` (`38.9%`) beat every small-first/hybrid route cleanly; capacity floor of `0.5B` (`10.0%`) on multi-step prompts cannot be erased by retries alone.
- **Holm Correction Eliminated Marginal `switching_aware_v2` Gain Over `0.5B`**: Raw `p = 0.0391` became `p_holm = 0.1172`.
- **Exploratory Feature Ablation**: `TfidfSvd (64-d)` (`0.8022` AUC) and `Lexical+Hardware` (`0.8010` AUC) matched/beat `MiniLM` (`0.7851`) on reused Phase 3 test splits without transformer RAM overhead.
- **Semantic Cache Stays Disabled**: `0/64` adversarial false hits still allows `<= 5.66%` 95% upper risk.

## 11. Engineering Decisions
Preserved frozen `models/router/v1/` untouched; added `switching_aware_v2` & `small_first_same_retry` alongside legacy baselines rather than altering history; kept `semantic_cache_enabled = False` and prompt persistence `False` by default; built `vite.demo.config.ts` (`base: "./"`) with pre-recorded traces so public portfolio hosting requires zero backend compute.

## 12. Final Outcomes
Delivered `v1.0.0` release candidate with `75` passing Python tests, `6` passing Vitest checks, `13` passing browser workflows, clean runtime venv validation, `-69.4%` frontend entry reduction (`751.49 → 229.88 kB`), `0` production npm vulnerabilities, and clean license attribution (`MIT` + `CC-BY-SA-4.0` dataset notices).

## 13. Limitations
Single Windows 11 i7-13620H CPU host only; `99/198` final subset evaluated; deterministic verification covers math/JSON/extraction/static Python AST rather than open-world factuality; localhost `127.0.0.1` single-user deployment only.

## 14. Future Research Directions
1. Replace `MiniLM` with lightweight `TfidfSvd` or quantized linear text features (`v2` router) validated on fresh unseen splits.
2. Benchmark multi-GPU vLLM/llama.cpp continuous batching where NVLink/VRAM KV-cache eviction changes switching economics.
3. Add domain-scoped NLI micro-verifiers and authenticated multi-tenant queuing (`Redis`/async worker pools) for server deployment.
