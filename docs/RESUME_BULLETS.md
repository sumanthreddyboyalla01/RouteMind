# RouteMind — ATS-Friendly Resume Bullets

> **Links to insert once published**:
> - GitHub Source: `https://github.com/sumanthreddyboyalla01/RouteMind` *(verified target remote; push pending)*
> - Static Recorded Demo: `[PUBLIC_DEMO_URL]` *(GitHub Pages / Cloudflare Pages URL after deployment)*

---

## Version A — AI Engineer

- Architected **RouteMind**, a hardware-aware local LLM routing and verification engine (`Python`, `FastAPI`, `Ollama`, `React/TypeScript`) featuring a `31,683`-parameter multi-task MLP (`424` pre-inference features across `2,034` real observations) predicting candidate correctness (`0.7851` held-out ROC-AUC, `71.0%` candidate accuracy), latency, and memory demand.
- Built zero-`regex` `_DirectTorchMiniLM` (`torch` + `tokenizers` + `safetensors`) matching `sentence-transformers` at cosine `1.000000000` (`+67.6 MB` RSS, `31.84 ms` uncached) and demonstrated via exploratory ablation that `11.2K`-param `TfidfSvd` routers reach `0.8022` ROC-AUC without transformer memory overhead.
- Implemented deterministic AST-arithmetic, JSON-schema, source-grounded entity extraction (`routemind_verif_v2`), and static Python AST verifiers paired with a single-lease `FallbackController`, recovering `+8 / 0` failures without model switches (`15.6%` vs `10.0%` static `0.5B`) and lifting `neural_residency_fallback` to `28.9%` (`p_holm = 0.0003` vs `0.5B`) across `693` live evaluations.
- Designed adversarial equivalence guards across `120` semantic cache test cases (`16` trap classes), achieving `81.25%` equivalent paraphrase hits and `0/64` held-out false reuse while transparently documenting statistical risk bounds (`95% CI <= 5.66%`) and keeping semantic caching opt-in.

---

## Version B — ML Systems / AI Infrastructure Engineer

- Engineered a single-worker **FastAPI + Ollama** local inference control plane enforcing non-overridable `ResourceGuard` RAM thresholds, monotonic `RequestDeadline` lifecycle budgets, FIFO scheduler backpressure queues, and `qwen3.5:4b` saturation safeguards on consumer CPU hardware (`15.70 GB` RAM).
- Diagnosed and fixed CPU model-switching latency bottlenecks (`2.7–3.7s` cold reload overhead causing naive switching collapse) via `ModelResidencyManager` and margin-gated `switching_aware_v2`, cutting mean private RAM by `45.3%` (`794.54 MB` vs `1,453.74 MB` static `1.5B`) across a `693`-run paired CPU benchmark.
- Implemented two-tier LRU + opt-in SQLite exact response caching over canonical SHA-256 `(query, context, model_digest, policy, verifier_version, namespace)` keys, reducing mean latency by `72.1%` (`272.20 ms → 76.01 ms`, `~1.0 ms` cache hits) on repeat workloads while refusing poisoned `INVALID` answers.
- Delivered production observability (PSUtil process-tree private RAM/RSS profiling, sanitized telemetry, SSE verified vs interactive token streaming with `AbortController` disconnect cancellation), sustaining `50/50` burst/sequential API requests with `+1.47 MB` RSS drift and cutting SPA JS entry size by `69.4%` (`751.49 kB → 229.88 kB`).

---

## Version C — ML Engineer / MLOps Engineer

- Constructed leakage-free, checksum-verified benchmark and training corpora (`routemind_v2.0.0`: `1,017` grouped queries / `2,034` paired CPU labels; `routemind_final_v7`: `300` independent queries with `0` overlap across prior phases), separating `MIT` synthetic splits from `CC-BY-SA-4.0` upstream dataset attributions.
- Built an end-to-end training, hyperparameter tuning, temperature-scaling calibration, and portable NumPy export pipeline (`models/router/v1/`, `117 KB`, `allow_pickle=False` with SHA-256 bundle integrity verification at startup).
- Automated rigorous statistical validation (`Wilson 95% CIs`, exact `McNemar`, `Holm-Bonferroni` multiplicity correction, paired `2,000`-resample bootstrap CIs, pre-registered `-5.0 pp` non-inferiority testing, and 3D Pareto frontier analysis) alongside `75` Python unit/live integration tests, `6` Vitest tests, and `13` headless Chrome E2E checks.
- Packaged reproducible runtime vs training environments (`requirements-runtime.txt` validated in fresh virtualenv, `@rollup/wasm-node` and cross-platform `scripts/launch.py` without OS policy bypasses) plus a static `dist-demo/` portfolio site (`VITE_DEMO_ONLY=true`) making zero localhost calls.
