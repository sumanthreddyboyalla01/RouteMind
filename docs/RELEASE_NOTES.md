# RouteMind `v1.0.1` Release Notes

**Release Date**: 2026-12-11  
**Target Remote**: `https://github.com/sumanthreddyboyalla01/RouteMind.git`  
**License**: MIT (original source code, synthetic corpora, custom router weights); see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) & [DATASET_LICENSES.md](../DATASET_LICENSES.md) for upstream `Apache-2.0` (`Qwen2.5`, `all-MiniLM-L6-v2`) and `CC-BY-SA-4.0` (`SQuAD`, `SNLI` extracts).

---

## `v1.0.1` Security, Verification & Release Remediation (`RM-01` – `RM-57`, `V5-01`)
- **Exact Numerical Arithmetic & Solver Contract (`V5-01`, `RM-50`, `RM-51`, `RM-55`)**: Replaced lossy float rounding (`0.0` solver rounding & `1e-9` floor) with bounded `fractions.Fraction`/`decimal.Decimal` AST evaluation, lossless solver output (`"0.0000000001"`, `"1/3"`), unconditional zero-vs-nonzero rejection, `UNCERTAIN` on unannotated non-terminating decimal approximations, `eval_v5` grading, and versioned cache/verification bumps (`routemind_verif_v5`, `routemind_resp_cache_v5`).
- **Narrow Scoped Extraction, Schema Budgets & Privacy (`RM-52`, `RM-53`, `RM-54`, `RM-57`, `RM-45`)**: Enforced explicit field-role matching and canonical extraction wrappers; added fail-closed `_SchemaValidationInconclusive` propagation (`status="ERROR"`, `format_valid=None`) across combinators/`$ref`; documented restricted Python regex support honestly (`ACCEPTED RISK`); enforced closed enum telemetry sanitization and explicit `allow_source_cache` opt-in; added SSE `dropped_intermediate_events` overflow counter & UI notice.
- **Verification & Dependencies**: `225` offline unit/security tests + `5` live Ollama integration tests (`230` total backend tests pass), `6/6` Vitest frontend tests, `0` PyPI OSV findings (`73` packages), `0` npm audit advisories (`347` packages), and headless Chrome live + CSP static demo verification. See [FINAL_STABLE_RELEASE_AUDIT.md](FINAL_STABLE_RELEASE_AUDIT.md).

---

## `v1.0.0` Architecture & Benchmark Foundation Highlights
- **Multi-Task Hardware-Aware Router (`models/router/v1`)**: `31,683` trainable parameters (`424 → 64`, `117 KB` NumPy runtime bundle, `allow_pickle=False`), `0.7851` Phase 3 held-out candidate ROC-AUC, `71.0%` candidate accuracy, `1.19–1.49 ms` cached inference.
- **Live Paired Benchmark (`routemind_final_v7`, `99` stratified queries × `7` policies = `693` CPU runs)**:
  - `always_1.5b`: **`38.9%`** `[29.5%, 49.2%]`, `1,341.99 ms`, `1,453.74 MB`
  - `neural_residency_fallback`: **`28.9%`** `[20.5%, 39.0%]` (`+18.9 pp` vs `0.5B`, Holm `p = 0.000305`; `-209.4 MB` RAM vs `1.5B`)
  - `switching_aware_v2`: `17.8%`, `794.54 MB` (**`-45.3%` private RAM** vs `1.5B`, `p_raw = 0.0391 → p_holm = 0.1172`)
  - `small_first_same_retry`: `15.6%`, `937.39 ms`, `783.67 MB`, `0` model switches, **`+8 / 0`** recovered/damaged
  - `always_0.5b`: `10.0%`, `628.66 ms`, `773.42 MB`
- **Caching & Guardrails**: Repeat mix scaled latency `-72.1%` (`272.20 ms → 76.01 ms`, `75%` repeats); `0/64` held-out adversarial false hits (semantic cache kept disabled by default due to `5.66%` upper binomial CI bound).
- **Control Plane & Static Portfolio Demo**: Single-worker FastAPI (`127.0.0.1:8000`) + 11-page React 19 UI (`229.88 kB` entry JS, `-69.4%`) + static `frontend/dist-demo/` bundle (`VITE_DEMO_ONLY=true`).

---

## Core Artifact SHA-256 Checksums
- `datasets/benchmarks/routemind_final_v7_corpus.jsonl`: `8d7cd6fe3ed366c501f609a016cb0d74e74973c00f6b09118167d28ae944ddbf`
- `datasets/benchmarks/routemind_final_v7_dev.jsonl`: `e7b9205ec2b03d69ea04f96fbb08ca3475bd8dbdf74f602631b1d39271aa95f3`
- `datasets/benchmarks/routemind_final_v7_eval.jsonl`: `306f43c77e4bebcec33e459952f8997799e5cc6efe4ee15036538969ffc59938`
- `models/router/v1/`: All 8 frozen artifacts pass `verify_router_bundle_integrity(Path("models/router/v1"))` (`valid=True`, `frozen_lock_valid=True`).
