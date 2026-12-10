# Changelog

## `[1.0.0]` — Phase 8: Final Release, Integrity Audit, Clean-Env Validation & Portfolio Packaging (2026-12-10)

### Added & Audited
- **Phase 8 Experimental Integrity Audit ([docs/FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md) §6)**: Documented `99`-query stratified evaluation subset out of `198` `routemind_final_v7_eval` items, exact recovery accounting (`Final = Initial + Recovered − Damaged`), Holm-Bonferroni adjusted vs raw p-values (`neural_residency_fallback` vs `0.5B` `p_holm = 0.000305`; `switching_aware_v2` vs `0.5B` `p_raw = 0.0391 → p_holm = 0.1172` exploratory), non-inferiority bounds distinction (`neural_residency_fallback` `CI = [-17.78, -2.22]` pp vs `always_0.5b/switching_aware_v2` strictly `< −5.0 pp`), and exploratory labeling of Phase 3 test-split ablations.
- **License & Dataset Attribution**: Added [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [DATASET_LICENSES.md](DATASET_LICENSES.md) (`MIT` synthetic corpora vs `CC-BY-SA-4.0` upstream SQuAD/SNLI extracts; raw dataset JSONL extracts excluded via `.gitignore`), and MIT [LICENSE](LICENSE).
- **Clean-Environment Runtime Validation**: Created isolated `.venv-clean`, installed lean `requirements-runtime.txt` + `npm ci`, verified frozen `router/v1` checksums, Ollama discovery, live FastAPI inference, and graceful `heuristic_fallback` without `torch`.
- **Static Portfolio Demo & Career Suite**: Bundled recorded Phase 7 overview, interactive recorded trace replay (`PlaygroundPage`), embedded screenshots (`frontend/public/screenshots/`), plots (`frontend/public/plots/`), recruiter-oriented [README.md](README.md), [RESUME_BULLETS.md](docs/RESUME_BULLETS.md), [PORTFOLIO_CASE_STUDY.md](docs/PORTFOLIO_CASE_STUDY.md), [DEMO_VIDEO_SCRIPT.md](docs/DEMO_VIDEO_SCRIPT.md), [LINKEDIN_PROJECT.md](docs/LINKEDIN_PROJECT.md), [INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md), and [RELEASE_NOTES.md](docs/RELEASE_NOTES.md).

### Security Hardening
- Enforced explicit `allow_pickle=False` on runtime `np.load` calls ([provider.py](backend/embeddings/provider.py), [neural_router.py](backend/routing/neural_router.py)) and hardened `.gitignore` against `.env*`, private SQLite caches, logs, PID files, and `datasets/raw/*.jsonl`.

---

## `[1.0.0-rc.1]` — Phase 7: Comprehensive Evaluation, Optimization & Release Candidate (2026-12-10)

### Added
- **Versioned Phase 7 Protocol & Evaluation Corpus**: Frozen `protocol_v7.0.0` ([docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md)) and `routemind_final_v7` (`300` unique queries: `102` dev / `198` eval, `0` Phase 1–6 overlap) via [benchmarks/final_workloads.py](benchmarks/final_workloads.py).
- **Margin-Gated & Zero-Switch Policies**: Added `switching_aware_v2` (prevents cold `1.5B` collapse via calibrated probability margin gating + RAM checks) and `small_first_same_retry` (zero-switch bounded corrective retry) while preserving frozen v1 baselines.
- **Expanded Statistical & Plot Pipelines**: Added [benchmarks/phase7_stats.py](benchmarks/phase7_stats.py) (Wilson 95% CIs, Holm-Bonferroni correction, paired bootstrap CIs, non-inferiority margin tests, empirical 3D Pareto frontier), [benchmarks/final_runner.py](benchmarks/final_runner.py), and [benchmarks/phase7_plots.py](benchmarks/phase7_plots.py).
- **Expanded Semantic Cache Validation & Ablations**: Added 120-case `phase7_validation.py` across 16 adversarial trap classes + [benchmarks/phase7_embedding_ablation.py](benchmarks/phase7_embedding_ablation.py) comparing `MiniLM` vs `TfidfSvd` vs `Lexical-Only`.
- **Policy-Compliant Launcher & Runtime Dependency Split**: Added cross-platform [scripts/launch.py](scripts/launch.py) and lean `requirements-runtime.txt`.
- **Frontend Optimization & Static Portfolio Build**: Route-level code splitting (`-69.4%` initial JS chunk reduction) plus standalone `frontend/vite.demo.config.ts` (`dist-demo/`).
- **Documentation & Portfolio Assets**: Added `DATASET_CARD.md`, `FINAL_EVALUATION.md`, `PERFORMANCE_REPORT.md`, `LIMITATIONS.md`, `REPRODUCIBILITY.md`, `RELEASE_CHECKLIST.md`, and `PORTFOLIO_SUMMARY.md`.

### Fixed
- **Zero-Regex MiniLM Parity Fallback**: Added `_DirectTorchMiniLM` (`torch` + `tokenizers` + `safetensors`) inside [backend/embeddings/provider.py](backend/embeddings/provider.py) matching `sentence-transformers` at cosine `1.000000000` (`max_abs_diff = 5.96e-8`) without triggering Windows Application Control blocks on `regex._regex.pyd`.
- **Semantic Intent Verbs & Ambiguity Guard**: Fixed missing `"add"`, `"subtract"`, `"divide"`, `"locate"`, `"retrieve"` synonyms and added `"ambiguous_deictic_intent"` check in [backend/caching/semantic_cache.py](backend/caching/semantic_cache.py).
- **Startup Security Cleanup**: Removed all `-ExecutionPolicy Bypass` flags from scripts and docs; verified Rollup WASM compatibility under Windows Application Control.

---

## `[0.6.0]` — Phase 6: Local Full-Stack AI Infrastructure Platform
- Added `backend/api/` FastAPI single-worker control plane (`127.0.0.1:8000`) with lifespan orchestration, SSE streaming, security middleware, and allowlisted historical experiment explorer.
- Added React 19 + TypeScript + Tailwind CSS v4 + Recharts 11-page dashboard (`frontend/`) and Playwright live browser verification (`docs/screenshots/`).
- Fixed `ExtractionVerifier` prose/conflicting-ID defects (`routemind_verif_v2`).

## `[0.5.0]` — Phase 5: Adaptive Response Verification, Bounded Fallback & Exact/Semantic Caching
- Added deterministic verification modules (`backend/verification/`), shared-deadline `FallbackController` (`backend/recovery/`), exact + conservative guarded semantic caches (`backend/caching/`), and `adaptive_v5.0.0` evaluation.

## `[0.4.0]` — Phase 4: Live Hardware-Aware Inference Orchestration
- Added `InferenceOrchestrator`, `HardwareStateManager`, `ModelResidencyManager`, `ResourceAwareScheduler`, `LivePolicyEngine` (`switching_aware`), and privacy-redacted live telemetry.

## `[0.3.0]` — Phase 3: Feature Engineering & Multi-Task Neural Router
- Trained & calibrated 31,683-parameter multi-task MLP (`models/router/v1/`) over 2,034 real CPU observations (`routemind_v2.0.0`).

## `[0.1.0 - 0.2.0]` — Phases 1–2: Local Inference Engine, `ResourceGuard`, Process-Tree Profiling & Corpus Engineering
- Built Ollama HTTP client, hardware profiler, automated evaluators, `ResourceGuard`, and grouped 1,017-query dataset pipeline.
