# Changelog

## `[1.0.1]` — Independent Security, Correctness, Research & Release Remediation (2026-12-11)

### Fixed (`RM-35` – `RM-57`, `V5-01`)
- **Fifth Audit Exact Rational & Zero/Nonzero Contract (`V5-01`)**: Replaced rounded float comparison (`round(..., 6)` & `1e-9` absolute tolerance floor) in `backend/verification/arithmetic.py` and `backend/evaluation/evaluator.py` (`eval_v5`) with bounded `fractions.Fraction`/`decimal.Decimal` AST evaluation (`safe_eval_arithmetic_expr_exact`), lossless rational solver formatting (`"0.0000000001"` / `"1/3"`), strict zero-vs-nonzero rejection, `UNCERTAIN` verdict for unannotated decimal approximations of non-terminating rationals, valid scientific-notation parsing (`1e-10`), `routemind_verif_v5` / `routemind_resp_cache_v5` version isolation, and verified zero grade drift across `post_audit_eval_v3` archives (`regraded_eval_v5_summary.json`).
- **Fourth Audit Contracts, Schema Budgets, Telemetry & Provenance (`RM-50` – `RM-57`)**: Enforced full-response canonical arithmetic & extraction wrapper contracts, duplicate-free JSON key checks, `_SchemaValidationInconclusive` propagation across combinators/`$ref` (`status="ERROR"`, `format_valid=None`), bounded regex syntax disclosure (`ACCEPTED RISK`), typed enum telemetry sanitization, explicit `allow_source_cache` opt-in, `.gitattributes -text` preservation & `ERRATUM_F42.md`, non-`unknown` Ollama digests & `post_audit_eval_v3` interleaved vs warm-blocked runs, and `dropped_intermediate_events` SSE overflow telemetry + Playground amber UI notice (`RM-45`).

### Fixed (`RM-01` – `RM-34`)
- **Cross-Platform Integrity & Clean-Clone Reproducibility (`RM-16`, `RM-18`, `RM-22`)**: Added `.gitattributes` (`-text` on frozen `models/router/v1/*`, `datasets/*`, and binary media) so LF/Linux and CRLF/Windows checkouts match exact SHA-256 bytes; committed sanitized snapshots in `datasets/benchmarks/recorded_experiments/`; added trust-anchor & non-circular `frozen_eval_config.json` enforcement + symlink/path-escape checks in `verify_router_bundle_integrity`; added explicit `runtime_mode` (`auto | neural | lean`) in `InferenceOrchestrator` failing loudly in `neural` mode instead of silently downgrading.
- **Response Verification & Input Contract (`RM-02`, `RM-03`, `RM-10`, `RM-23`, `RM-24`, `RM-27`)**: Prevented partial arithmetic parses (`2 plus 3 times 4` evaluated end-to-end), negated answers, conflicting answers (`6 or 5`), and unsolicited units; added boundary-exact + field-role + negated-source association in `ExtractionVerifier`; implemented full strict RFC-8259 JSON + nested Schema validator (`strict_json_loads`, remote `$ref` rejection, duplicate keys/NaN rejection, bool-vs-int strictness, valid `null`); fixed `VerificationEngine` aggregation (`GeneralResponseVerifier` failures like `done_reason="length"` & `ERROR` propagation); added Pydantic constraint/schema validation (`HTTP 422`) and forwarded `<UNTRUSTED_SOURCE_DATA>` & contracts in initial and recovery prompts.
- **Caching & Privacy (`RM-01`, `RM-04`, `RM-07`, `RM-08`, `RM-09`, `RM-11`, `RM-13`, `RM-31`)**: Included all effective constraints/modes/schemas/recovery settings in `ExactResponseCache.build_key`, added live re-verification on cache hits, bumped `CACHE_SCHEMA_VERSION` to `v2`, defaulted `allow_unverified_exact_cache=False`, scanned full contexts for sensitive/personalized/temporal content, enforced `persist_opt_in=False` zero disk reads (`C12`), fixed semantic operator/entity/format signatures, bounded semantic memory LRU + bytes + active TTL purge, removed global `semantic_cache.enabled` mutation & `ex_res` bug, added recursive telemetry redaction + bounded log rotation + CSV formula escaping.
- **API, Middleware, Residency, Budgets & Launcher (`RM-05`, `RM-06`, `RM-12`, `RM-14`, `RM-19`, `RM-26`, `RM-32`, `RM-34`)**: Rewrote `LocalSecurityMiddleware` as pure streaming ASGI counting bytes chunk-by-chunk during `receive()` (`HTTP 413`), enforced strict loopback `Host:port`/same-origin validation and `X-RouteMind-Token` (`require_local_admin_token`) on state-changing admin routes, fixed `ModelResidencyManager` atomic transition condition locks (`_unloading`/`_loading`), removed `8`-token budget floor overflow in `RecoveryBudget.next_token_limit`, emitted true lifecycle SSE order with bounded queue & redacted errors, and added PID `create_time` + `cmdline`/`cwd` verification in `scripts/launch.py`.
- **Evaluation, Dependency Supply Chain, Static Security & Docs (`RM-15`, `RM-17`, `RM-20`, `RM-21`, `RM-25`, `RM-28`, `RM-29`, `RM-30`, `RM-33`)**: Hardened `backend/evaluation/evaluator.py` (`E01–E04`), honored explicit `verification_mode="none"` (`A11`), added clustered bootstrap in `phase7_stats.py` and unique-template post-audit eval `benchmarks/post_audit_eval.py`, upgraded `vitest@^5.1.2` (`0` npm advisories), `setuptools 84.2.1`, `filelock 4.4.2` (`0` PyPI OSV findings), generated `requirements-lock.txt`, `requirements-runtime-lock.txt`, `docs/SBOM.json`, `frontend/public/_headers` (CSP/nosniff/DENY), `/screenshots` + `/plots` mounts in `main.py`, `datasets/processed/LICENSE.md` (`CC-BY-SA-4.0`), and reconciled `ArchitecturePage.tsx` & `README.md`.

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
