# RouteMind — Engineering Portfolio & Interview Summary

## 1. One-Sentence Summary

RouteMind is a local-first, hardware-aware LLM inference orchestration, neural routing, deterministic verification, and adaptive caching engine built to optimize accuracy, latency, and RAM trade-offs on constrained CPU-only hardware at zero external API cost.

---

## 2. Concise Technical Overview

Running open-weight models locally on a 16 GB CPU-only workstation exposes severe capacity constraints: loading a 4B model saturated RAM at `98.4%` (`34.2 s` latency), while naive per-query switching between `qwen2.5:0.5b` and `qwen2.5:1.5b` triggers `2.7–3.7 s` cold-load penalties. RouteMind combines a 424-feature multi-task neural performance predictor (31,683 parameters exported cleanly to NumPy), `ResourceGuard` pre-load protection, residency-aware single-slot scheduling, domain-scoped deterministic verification, bounded same-model/cross-model retry recovery, two-tier embedding/exact response caching, and a full-stack FastAPI + React/TypeScript operational control plane.

---

## 3. Core Engineering Contributions

1. **Multi-Task Performance Prediction & Portable Inference (`training/`, `backend/routing/`)**: Candidate-conditioned MLP predicting quality probability (`ROC-AUC = 0.7851` frozen test; `TfidfSvd 64-d` Phase 7 ablation improved to `0.8022` AUC & `96.3 MB` RAM MAE), log-latency, and private memory with SHA-256 verified weights (`models/router/v1/`).
2. **Hardware & Residency Control Plane (`backend/monitoring/`, `backend/orchestration/`)**: Timestamped `psutil` process-tree memory tracking (`rss` vs non-overlapping private bytes), non-overridable `ResourceGuard` limits, monotonic request deadlines, cooperative cancellation, and `switching_aware_v2` margin-gated selection.
3. **Deterministic Verification & Bounded Recovery (`backend/verification/`, `backend/recovery/`)**: Safe AST arithmetic, JSON schema/field validation, entity source-grounding (`ExtractionVerifier`), static AST syntax checks, and bounded `FallbackController` retries inside a single outer deadline — zero `eval()`, zero host code execution, zero claims of general factual truth.
4. **Two-Tier & Privacy-First Caching (`backend/caching/`)**: Content-hash LRU+SQLite embedding cache (`0.039 ms` memory hit), canonical exact verified cache (`0.9–1.0 ms` hit, disk persistence disabled by default), and disabled-by-default adversarial semantic cache (`0.0%` false reuse over 64 held-out traps across 16 trap classes).
5. **Local Full-Stack Platform (`backend/api/`, `frontend/`)**: FastAPI SSE server strictly bound to `127.0.0.1` (`workers=1`) with localhost DNS-rebinding/CSRF guards, route-split React 19 UI (`-69.4%` initial JS bundle reduction), and an offline-capable `Recorded Demo` mode (`dist-demo/`).

---

## 4. Verified Quantitative Results & Honest Negative Findings

### Strongest Verified Results (With Exact Artifacts)
- **Zero-Switch Bounded Recovery (`results/phase7_final_eval/summary.json`, `n=99`/`90` objective)**: `small_first_same_retry` achieved **`+8 / 0`** recovered vs damaged responses (`6+8-0=14`, `15.6%` pure-LLM E2E, `937.4 ms` latency, `783.7 MB` RAM, `0` switches); `neural_residency_fallback` gained **`+18.9 pp`** over `always_0.5b` (`28.9%`, confirmative Holm `p = 0.000305`) while saving `-209.4 MB` vs `always_1.5b`.
- **Phase 7 Pareto Margin Optimization (`results/phase7_final_eval/summary.json`)**: `switching_aware_v2` eliminated static `1.5B` collapse (`87/99` routed to `0.5B`), saving **`659 MB`** mean private RAM (`794.5 MB` vs `1,453.7 MB`) with an exploratory `+7.8 pp` edge over `always_0.5b` (`p_raw = 0.0391`, `p_holm = 0.1172`).
- **Exact Repeat Cache Scaling (`results/phase7_cache_workloads.json`)**: Across `0% -> 75%` exact repeat rates, mean latency dropped **`272.20 ms -> 76.01 ms`** (`0.93 ms` cache hit) while refusing `INVALID` arithmetic cache poisoning.
- **Expanded Adversarial Cache Validation (`results/phase7_cache_adversarial.json`, `n=80` held-out)**: `81.25%` equivalent paraphrase hit rate (`[57.0%, 93.4%]`) and **`0.0%` false reuse** (`0/64`, 95% CI `[0.0%, 5.66%]`).
- **Embedding Ablation (`results/phase7_embedding_ablation.json`)**: Zero-`regex` `_DirectTorchMiniLM` achieved cosine `1.000000000` parity at `+67.6 MB` RSS; `TfidfSvd (64-d)` (`11,203` params, `2.56 ms` uncached) achieved `0.8022` ROC-AUC & `96.3 MB` RAM MAE on Phase 3 splits.
- **Frontend & API Optimization (`results/phase7_serving_benchmark.json`)**: Code splitting reduced initial JS from `751.49 kB` (`210.54 kB` gzip) -> **`229.88 kB` (`71.94 kB` gzip)** (`-69.4%`); API handled `50/50` sustained requests with `0` errors and `+1.47 MB` RSS drift.

### Important Honest Negative Findings
- **H3 Accuracy Non-Inferiority Not Established on Hard Tasks**: On the `99`-query stratified subset (`90` objective) of `routemind_final_v7_eval`, `always_1.5b` (`38.9%`) outperformed `always_0.5b` (`10.0%`, `p = 2.98e-8`), `small_first_same_retry` (`15.6%`, `CI [−33.3, −13.3] pp`), and `switching_aware_v2` (`17.8%`, `CI [−31.1, −11.1] pp`) beyond the `-5.0 pp` margin, while `neural_residency_fallback` (`28.9%`, `CI [−17.8, −2.2] pp`) failed non-inferiority (`-17.8 < -5.0`). Small models cannot substitute for `1.5B` capacity on complex reasoning without accuracy loss.
- **Exploratory Feature Ablation (`150` Phase 3 Test Queries Reused)**: Lightweight `TfidfSvd` (`0.8022` AUC) and pure `Lexical+Hardware+Candidate` (`0.8010` AUC) beat `MiniLM` (`0.7851` AUC) on Phase 3 held-out splits without carrying transformer weights.
- **Semantic Caching Kept Disabled by Default**: `0/64` false hits still allows up to `5.66%` upper-bound error risk at 95% confidence.

---

## 5. Resume Bullet Points (Grounded Exclusively in Artifacts)

- Engineered **RouteMind**, a local-first LLM routing & inference control plane (FastAPI, React 19/TypeScript, Ollama CPU runtime) enforcing `ResourceGuard` memory bounds, monotonic deadlines, and SSE verified/interactive streaming (`127.0.0.1` loopback security).
- Trained and exported a `31,683`-parameter multi-task PyTorch MLP (`models/router/v1`, NumPy runtime) predicting candidate correctness (`ROC-AUC = 0.7851`), latency, and private RAM over `2,034` real observations; showed via ablation that `11.2K`-param `TfidfSvd` routers reach `0.8022` AUC at `2.56 ms` uncached transform time.
- Built deterministic AST/JSON/extraction verifiers and bounded fallback recovery achieving `+8/0` zero-switch recoveries (`783.7 MB` RAM) and `+18.9 pp` over static `0.5B` (`p = 0.000076`) across `693` controlled Phase 7 evaluations (`results/phase7_final_eval`).
- Implemented exact & adversarial-guarded semantic caching achieving `272.2 ms -> 76.0 ms` mix speedup (`75%` repeats) with `0/64` false reuse across 16 trap classes (`95% CI <= 5.66%`), plus code-splitting cutting initial SPA JS by `-69.4%` (`751.5 -> 229.9 kB`).

---

## 6. Key Interview Q&A

- **Q: Why did static `always_1.5b` win overall accuracy (`38.9%`) on Phase 7?**  
  *A*: On multi-step reasoning and trace prompts, `qwen2.5:0.5b` hit a hard capability floor (`10.0%`). RouteMind does not mask that: its value lies in exposing the empirical Pareto frontier — saving `~660–680 MB` private RAM on constrained systems, avoiding `2.7–3.7s` cold switches via `switching_aware_v2` / `small_first_same_retry`, recovering objective format errors deterministically, and enforcing safety limits.
- **Q: Why didn't you deploy MiniLM semantic caching ON by default?**  
  *A*: Even after fixing `task_intent_mismatch` verbs and adding 16 trap guards (achieving `0/64` false hits on eval), binomial 95% Wilson CI over `n=64` negatives still allows up to `5.66%` potential false reuse on unseen edge cases — unacceptable without explicit opt-in or strict narrow-domain scoping.
- **Q: How did you resolve Windows Application Control blocking `regex` and native `rollup` DLLs without weakening OS security?**  
  *A*: Switched Vite/Vitest cleanly to official WebAssembly `@rollup/wasm-node@4.70.2`, and implemented a zero-`regex` `_DirectTorchMiniLM` loader (`torch` + `tokenizers` + `safetensors`) verified against cached `sentence-transformers` embeddings at `cos = 1.000000000` (`5.96e-8` max abs diff).
