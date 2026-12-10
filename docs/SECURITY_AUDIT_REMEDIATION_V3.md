# RouteMind `v1.0.1` — Fourth Audit Security, Verification & Reproducibility Remediation (`RM-50` – `RM-57`)

**Audited Commit**: `523e52412b3a6f36da360c69d71aa9809f0476c8` (`remediate/v1.0.1`)  
**Remediation Register**: `RM-50` – `RM-57` reconciled with `RM-01` – `RM-49` and all diagnostic checks `F01` – `F47`  
**Machine-Readable Ledger**: [docs/audit_v101/ledger.json](file:///d:/Project2/docs/audit_v101/ledger.json)  
**Architectural Direction**: Replaced open-ended natural-language verification heuristics with narrowly defined, explicit verification contracts that fail closed (`UNCERTAIN`, `UNSUPPORTED`, `INVALID`, or `ERROR`) outside supported grammars, preserved all historical datasets and Phase 1–`v2` records unmodified, and kept `models/router/v1/` frozen and semantic cache `OFF` by default.

---

## 1. Pre-Patch Reproduction on Commit `523e524`

Executed **prior** to any code edits on branch `remediate/v1.0.1`:
1. Fourth audit diagnostic probe runner (`04_fourth_audit_probes.py` -> [pre_patch_fourth_audit_probes.json](file:///d:/Project2/docs/audit_v101/logs/pre_patch_fourth_audit_probes.json)): **`TOTAL=47, PASS=19, FAIL=28`** (`F42` passed on LF checkout while `F01–F07, F11–F12, F15–F17, F24–F33, F36–F40, F43` failed, matching the independent report's findings).
2. Translated pytest suite ([test_fourth_audit_probes.py](file:///d:/Project2/tests/security/test_fourth_audit_probes.py) -> [pre_patch_pytest_fourth.txt](file:///d:/Project2/docs/audit_v101/logs/pre_patch_pytest_fourth.txt)): **`18 failed, 7 passed in 10.79s`**.

---

## 2. Targeted Fixes for `RM-50` – `RM-57` and `RM-45`

| Finding | Root Cause Fixed | Modified Modules | Verification Evidence | Status |
|---|---|---|---|---|
| **RM-50** | Permissive last-line/Step-prefix numeric fallback, unvalidated JSON duplicate keys, sloppy `%`-to-arbitrary-unit permission (`5 kilograms` on `10% of 50`), broad output-directive suffix stripping (`explain photosynthesis`), and fixed coarse tolerance (`1e-6` accepting `0` for `1/100000`). | [arithmetic.py](file:///d:/Project2/backend/verification/arithmetic.py) | `test_rm50_*` (`F01–F07` rejected `INVALID`/`UNCERTAIN`/`UNSUPPORTED`, `F08–F10` valid controls pass) | **FIXED** |
| **RM-51 / RM-36** | Reverification cached false multi-line proof via RM-50 gap; recovery `done_reason` also failed to refresh after retry switched `"length"` -> `"stop"`. | [storage.py](file:///d:/Project2/backend/caching/storage.py) (`v4`), [exact_cache.py](file:///d:/Project2/backend/caching/exact_cache.py) (`v3`/`v4`), [admission.py](file:///d:/Project2/backend/caching/admission.py) (`v4`), [orchestrator.py](file:///d:/Project2/backend/orchestration/orchestrator.py) | `test_rm51_rm36_*` + live `test_live_fastapi_generate_explain_verify_and_cache` (5/5 integration pass) | **FIXED** |
| **RM-52** | Extraction fell back to token matches across unrelated source fields (`Order number INV-9000` for invoice query) and accepted arbitrary trailing claims (`F12`). | [extraction.py](file:///d:/Project2/backend/verification/extraction.py) | `test_rm52_*` (`F11–F12` rejected `UNCERTAIN`/`INVALID`; `F13–F14` & `test_phase5_adaptive.py` pass) | **FIXED** |
| **RM-53** | `_ValidationBudget.consume()` returned ordinary `False`/failures inside combinator temp lists, inverting exhaustion under `not` / `if` and undercounting `contains`. | [structured_json.py](file:///d:/Project2/backend/verification/structured_json.py) (`_SchemaValidationInconclusive`) | `test_rm53_*` (`F15–F17` return `ERROR`, `format_valid=None`, `passed=False`; `F18–F23` preserved) | **FIXED** |
| **RM-54** | Heuristic pattern screening accepted catastrophic-backtracking candidates (`F24–F26`) without strict supported pattern subset. | [structured_json.py](file:///d:/Project2/backend/verification/structured_json.py) (`_validate_safe_regex`) | `test_rm54_*` (`F24–F26` fail closed `ERROR`; `F23` `^[a-z]{1,8}$` valid) | **ACCEPTED RISK** (scoped to simple regex subset; not general ReDoS sandbox) |
| **RM-55** | Numeric/classification grader missed relational assertions (`2+3 is 9`), attached units (`5kg`), counterfactuals (`should have been 5`), `"cannot determine"` / `"Do not answer"`, and `structured_json_fields` skipped full schema & disallowed fence checks. | [evaluator.py](file:///d:/Project2/backend/evaluation/evaluator.py) (`EVALUATOR_VERSION="eval_v4"`) | `test_rm55_*` (`F27–F35`); read-only `v2` regrade [regraded_eval_v4_summary.json](file:///d:/Project2/docs/audit_v101/post_audit_eval_v2/regraded_eval_v4_summary.json) | **FIXED** |
| **RM-56** | Missing `-text` gitattributes on `post_audit_eval_*`, `"unknown"` model digests in `v2`, partial manifest check instead of full field rehash, no per-row key recompute, and only interleaved switching schedule. | [.gitattributes](file:///d:/Project2/.gitattributes), [post_audit_eval.py](file:///d:/Project2/benchmarks/post_audit_eval.py) (`v3`), [ERRATUM_F42.md](file:///d:/Project2/docs/audit_v101/post_audit_eval_v2/ERRATUM_F42.md) | `test_rm56_*`, `post_audit_eval_v3` (interleaved), `post_audit_eval_v3_warm_blocked` | **FIXED** |
| **RM-57** | Free-text strings (`degraded_reason`, `recovery_reason`, `resource_guard_events`, `excluded_candidates`) bypassed telemetry key allowlists; default exact cache admitted `source_text` containing sensitive text not matching minimal regexes. | [telemetry.py](file:///d:/Project2/backend/monitoring/telemetry.py), [admission.py](file:///d:/Project2/backend/caching/admission.py) | `test_rm57_*` (`F37` stripped in JSONL & memory sanitizer; `F38–F41` rejected unless `allow_source_cache=True`; stateless `vr_arith` kept) | **FIXED** |
| **RM-45** | Out-of-band terminal event protected against queue full drop, but overflowed intermediate delta loss had no count indicator. | [inference.py](file:///d:/Project2/backend/api/routes/inference.py) (`dropped_intermediate_events`) | `test_rm45_sse_reports_overflow_count_on_saturation` | **PARTIALLY FIXED** (overflow reported; bounded queue drops excess token deltas) |

---

## 3. Immutable `v2` Regrade & Separately Versioned `v3` Live Benchmarks (`RM-55`, `RM-56`)

1. **Historical `post_audit_eval_v2` Read-Only Regrade (`eval_v4`)**:
   Original files in `docs/audit_v101/post_audit_eval_v2/` remain **unmodified**, accompanied by [ERRATUM_F42.md](file:///d:/Project2/docs/audit_v101/post_audit_eval_v2/ERRATUM_F42.md) explaining the LF vs CRLF byte difference. Read-only re-evaluation across all 72 archived records (`regraded_eval_v4_summary.json`) identified **6 grade changes**, all on `pa_json_00` (`"Return strict JSON only..."`), where every tested policy wrapped JSON in ` ```json ` fences previously accepted by `eval_v3` and now rejected by `eval_v4`.
2. **Versioned `routemind_post_audit_v3` (`interleaved`, 12 items × 6 policies = 72 live calls, verified Ollama digests)**:
   - `always_0.5b`: 5/12 (`41.67%`), mean latency `1239.91 ms`, mean RAM `1040.4 MB`, `1` switch.
   - `always_1.5b`: 8/12 (`66.67%`), mean latency `2612.81 ms`, mean RAM `1345.63 MB`, `6` switches (interleaved model-switching overhead).
   - `query_length_heuristic`: 6/12 (`50.0%`), `1655.14 ms`, `4` switches.
   - `small_first_same_retry`: 5/12 (`41.67%`), `1290.66 ms`, `1` switch.
   - `switching_aware_v2`: 5/12 (`41.67%`), `1653.04 ms`, `3` switches.
   - `neural_residency_fallback`: 6/12 (`50.0%`), `1021.18 ms`, `1` switch.
3. **Separate Warm Contiguous `blocked` Steady-State Check (`post_audit_eval_v3_warm_blocked`, 6 items × 3 policies = 18 calls)**:
   - `always_0.5b`: 3/6 (`50.0%`), `1140.81 ms`, `734.96 MB` RAM, `0` switches.
   - `always_1.5b`: 4/6 (`66.67%`), `2115.84 ms`, `1352.98 MB` RAM, `1` switch.
   - `neural_residency_fallback`: 4/6 (`66.67%`), `3955.93 ms`, `1253.51 MB` RAM, `2` switches.
   *Interpretation*: Separating `blocked` from `interleaved` confirms prior fourth-audit warnings: interleaved switching penalizes static `always_1.5b` latency, whereas under warm contiguous execution `always_1.5b` executes faster than adaptive fallback on this small pilot. No broad generalization claim is made from 12 items.

---

## 4. Verification, Dependencies & Build Matrix

- **Offline Python Unit + Security Suite (`tests/unit tests/security`)**: **`221 passed in 40.49s`**, exit `0` ([post_patch_pytest_offline.txt](file:///d:/Project2/docs/audit_v101/logs/post_patch_pytest_offline.txt)). Includes `25/25` in `test_fourth_audit_probes.py`, `67` original probe encodings (`A12`/`A13` adapted regressions documented), `47` third-audit regressions, `12` Step 1–6 regressions, and `70` Phase 1–7 unit tests.
- **Unmodified Diagnostic Replay**:
  - `04_replay_verifier_and_grader.py`: **`30/30` pass** (`N01–N24, N31–N37`).
  - `04_fourth_audit_probes.py` post-patch ([post_patch_fourth_audit_probes.json](file:///d:/Project2/docs/audit_v101/logs/post_patch_fourth_audit_probes.json)): **`45/47` pass** (`F01–F42, F44, F46–F47` pass; only `F43` and `F45` target the intentionally immutable `post_audit_eval_v2` folder).
- **Live Ollama Integration (`tests/integration -q`)**: **`5 passed in 29.24s`**, exit `0`.
- **Clean Pinned Runtime Venv (`requirements-runtime-lock.txt`)**: Fresh `venv` + `pip check` (`No broken requirements found.`) + lean mode initialization passed; `requirements-lock.txt` matches `.venv` `pip freeze` with `0` drift.
- **Fresh Point-in-Time Dependency Scans**:
  - PyPI OSV batch ([python_osv_audit_v4.json](file:///d:/Project2/docs/audit_v101/python_osv_audit_v4.json)): `73` packages scanned (`2026-12-10T17:55:04Z`) → **`0` findings**.
  - `npm audit --json` ([npm_audit_v4.json](file:///d:/Project2/docs/audit_v101/npm_audit_v4.json)): `347` packages → **`0` findings** (`info/low/moderate/high/critical = 0`).
- **Frontend & Headless Browser E2E + CSP**: `eslint src` exit `0`, `vitest run` **`6/6` passed**, `tsc -b && vite build` (`dist/`) exit `0`, `vite build --config vite.demo.config.ts` (`dist-demo/`) exit `0`; Chrome headless verified `11/11` views, settings `PATCH` (`200`), mobile scroll width (`390x844`), zero console/page errors, strict CSP headers (`_headers`), and zero localhost/API requests from `dist-demo/`.
- **Frozen Router & Historical Experiment Integrity**: `verify_router_bundle_integrity(models/router/v1)` `8/8` valid + frozen lock pass; `datasets/benchmarks/recorded_experiments/manifest.sha256.json` `110/110` SHA-256 checks pass.

---

## 5. Scoped Experimental Release Readiness

- **Scope Supported**: Single-user loopback (`127.0.0.1`, `workers=1`) local inference research & portfolio workbench, plus standalone read-only `frontend/dist-demo/` portfolio site.
- **Not Claimed**: Public/multi-tenant authentication or DoS hardening, general open-ended LLM factual verification, full JSON Schema Draft 2020-12 or arbitrary PCRE support, general PII recognition via regexes alone, or general semantic cache paraphrase equivalence (`semantic_cache_enabled=False` by default).

---

## 6. Fifth Audit Final Release Correction (`V5-01`, `RM-54`, `RM-45`)

**Audited Archive Commit**: `6a7a45aa68c6e2aa61fb3c3d689efe84683ea8c0`

1. **`V5-01` Numerical Precision, Evaluator & Strict Cache (`FIXED`)**:
   - **Pre-patch defect**: `ArithmeticVerifier` rounded `deterministic_answer` to 6 decimal places (`0.0` for `1/10000000000`) and applied a `1e-9` absolute tolerance floor in both [arithmetic.py](file:///d:/Project2/backend/verification/arithmetic.py) and [evaluator.py](file:///d:/Project2/backend/evaluation/evaluator.py), verifying/grading/caching `"0"` for `"What is 1/10000000000?"` (`4/4` failures in pre-patch [test_fifth_audit_v5_01.py](file:///d:/Project2/tests/security/test_fifth_audit_v5_01.py)).
   - **Fix**: Replaced float-rounded comparison with bounded exact `fractions.Fraction`/`decimal.Decimal` AST evaluation (`safe_eval_arithmetic_expr_exact`, `_MAX_ABS_RESULT=10**18`), lossless solver serialization (`"0.0000000001"` for terminating decimals, `"1/3"` for rationals), unconditional rejection of zero vs nonzero (`(pred == 0) != (expected == 0)`), `UNCERTAIN` verdict on unannotated non-terminating decimal approximations (`"0.3333"` for `"1/3"` without `constraints["approximate_tolerance"]`), valid scientific notation support (`"1e-10"`), upgraded `EVALUATOR_VERSION="eval_v5"`, and bumped `VERIFICATION_VERSION="routemind_verif_v5"` & `CACHE_SCHEMA_VERSION="routemind_resp_cache_v5"`.
   - **Read-only Archive Regrade (`eval_v5`)**: Regrading all 72 `post_audit_eval_v3` and 18 `post_audit_eval_v3_warm_blocked` records under `eval_v5` produced **`0` grade changes** ([regraded_eval_v5_summary.json](file:///d:/Project2/docs/audit_v101/post_audit_eval_v3/regraded_eval_v5_summary.json)); `v2` retains historical files unchanged with `regraded_eval_v5_summary.json` showing the same 6 `pa_json_00` flips.
   - **Post-patch suite**: `tests/unit tests/security` -> **`225 passed in 11.39s`**, `0` failures ([post_patch_pytest_offline_v5.txt](file:///d:/Project2/docs/audit_v101/logs/post_patch_pytest_offline_v5.txt)).
2. **`RM-54` Bounded Regex Disclosure (`ACCEPTED RISK`)**: Explicitly documented in [structured_json.py](file:///d:/Project2/backend/verification/structured_json.py) that `_validate_safe_regex` restricts syntax using Python stdlib `re` rather than a non-backtracking DFA engine and is NOT a formally guaranteed interruptible execution sandbox.
3. **`RM-45` Streaming Overflow Notice (`PARTIALLY FIXED`)**: Added explicit amber overflow notice in [PlaygroundPage.tsx](file:///d:/Project2/frontend/src/pages/PlaygroundPage.tsx) (`dropped_intermediate_events`) while retaining out-of-band terminal SSE completion and verified/buffered default recommendations.
