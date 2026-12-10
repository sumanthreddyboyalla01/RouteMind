# RouteMind Phase 3 Experiment Results & Empirical Analysis

## 1. Full Corpus Cross-Model Baseline (`routemind_v2.0.0`, 1,017 Queries × 2 Models = 2,034 Observations)

Aggregated across compatible runs `exp_20261209_154629_4156f5`, `exp_20261209_163113_255111`, `exp_20261209_162718_fc0173`, and `exp_20261209_170813_25cd09` (`mode="warm"`, `num_ctx=1024`, `temperature=0.0`, `stream=True`):

| Model | Evaluable / Total | Completed Accuracy (95% Wilson CI) | Mean Latency | Median Latency | P95 Latency | Mean Tok/s | Mean Private RAM (Max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:0.5b` | 1017 / 1017 | **41.5%** `[38.5%, 44.5%]` | 2,059.78 ms | **339.97 ms** | 5,150.52 ms | **50.41 tok/s** | **~830 MB** (`934.1 MB` train max) |
| `qwen2.5:1.5b` | 1017 / 1017 | **53.6%** `[50.5%, 56.6%]` | **1,052.16 ms** | 460.30 ms | **2,607.56 ms** | 33.88 tok/s | `~1,550 MB` (`1,816.9 MB` train max) |

- **Pairwise Disagreement**: `26.6%` (`348` both correct, `74` only `0.5b` correct, `197` only `1.5b` correct, `398` both wrong).
- **Offline Oracle Reference (`results/analytics_full_corpus/analytics_report.md`)**:
  - Correct-model coverage: `619 / 1,017` (**60.9%**). Abstention rate (neither correct): `398 / 1,017` (**39.1%**).
  - Oracle answered-only mean / median latency (`n = 619`): `659.20 ms` / `376.83 ms` (`349` `0.5b`, `270` `1.5b`).
  - Oracle full-workload policy with latency-first fallback (`n = 1,017`): `60.9%` accuracy `[57.8%, 63.8%]`, `562.14 ms` mean / `350.21 ms` median latency (`614` `0.5b`, `403` `1.5b`).

## 2. Phase 2 Failure Taxonomy Audit (`exp_20261209_154629_4156f5`, 150 Train Queries)

Using `backend/evaluation/taxonomy.py`:
- `qwen2.5:0.5b` failed `101 / 150` queries due to: `81` semantic errors, `16` truncated outputs (`done_reason="length"` at mean `66.0` tokens — mostly verbose LaTeX derivations hitting 48–128 token limits), and `4` answer-format/instruction-following errors. Truncations raised `0.5b` tail mean latency (`4,752 ms` on first 150 train queries vs `478–585 ms` when non-verbose on validation/test).
- `qwen2.5:1.5b` failed `72 / 150` queries: `67` semantic errors, `5` answer-format failures, and `0` truncations.

## 3. Validation Model Selection, Seed Stability & Calibration (`n = 300` Obs / `150` Queries)

- **Hyperparameter Sweep**: `shallow_64_lr1e3` (`31,683` params) won validation selection (`val_loss = 0.7024`, `ROC-AUC = 0.7578`, `accuracy = 69.33%`, `PR-AUC = 0.7836`, latency `MAE = 203.9 ms`, private memory `MAE = 108.5 MB`).
- **3-Seed Stability (`shallow_64_lr1e3`)**: Seed `42` (`val_auc = 0.7578`), Seed `7` (`0.7434`), Seed `2026` (`0.7512`) -> mean `0.7508`, std `0.0059`.
- **Temperature Scaling (`T = 1.016`)**: Raw ECE `0.0781` -> Calibrated ECE `0.0795`, Brier `0.2003`, NLL `0.5871`.

## 4. Frozen Held-Out Test Comparison (`datasets/processed/test.jsonl`, `n = 150` Queries / `300` Obs)

Notice: Test evaluation ran strictly **once** under SHA-256 locked `frozen_eval_config.json` (`metadata_sha256` & `weights_sha256` verified).

| Routing Strategy | E2E Acc (95% CI) | Answered Acc | Cov | Mean Lat | P95 Lat | Mean Priv RAM | McNemar p vs 1.5B | Selections (`0.5b / 1.5b`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_qwen2.5:0.5b` | 42.0% `[34.4, 50.0]` | 42.0% | 100% | 585.4 ms | 1884.9 ms | 798.5 MB | 0.371 | `150 / 0` |
| `always_qwen2.5:1.5b` | 46.7% `[38.9, 54.6]` | 46.7% | 100% | 1561.9 ms | 2487.7 ms | 1477.5 MB | — | `0 / 150` |
| `random_seed_42` | 44.0% `[36.3, 52.0]` | 44.0% | 100% | 774.0 ms | 2217.7 ms | 1138.3 MB | 0.557 | `75 / 75` |
| `query_length_heuristic_160` | **51.3%** `[43.4, 59.2]` | 51.3% | 100% | 808.4 ms | 2184.9 ms | 1346.5 MB | 0.119 | `29 / 121` |
| `resource_aware_heuristic` | 45.3% `[37.6, 53.3]` | 45.3% | 100% | 893.6 ms | 2401.1 ms | 1346.9 MB | 0.727 | `30 / 120` |
| `logistic_regression_no_abstain` | 46.7% `[38.9, 54.6]` | 46.7% | 100% | 1561.9 ms | 2487.7 ms | 1477.5 MB | N/A | `0 / 150` |
| `hist_gbdt_no_abstain` | 44.7% `[36.9, 52.7]` | 44.7% | 100% | 1458.5 ms | 2460.5 ms | 1373.4 MB | 0.453 | `24 / 126` |
| `neural_router_balanced_no_abstain` | 46.7% `[38.9, 54.6]` | 46.7% | 100% | 1548.3 ms | 2403.7 ms | 1432.0 MB | N/A | `10 / 140` |
| `neural_router_balanced_abstain` | 38.0% `[30.6, 46.0]` | **65.5%** | 58.0% | 1112.1 ms | 2492.1 ms | 1453.3 MB | <0.001 | `4 / 83 (+63 abstain)` |
| `neural_router_latency_first` | 42.7% `[35.0, 50.7]` | 42.7% | 100% | **837.5 ms** | 2403.7 ms | **1167.4 MB** | 0.180 | `69 / 81` |
| `neural_router_memory_first` | 42.0% `[34.4, 50.0]` | 42.0% | 100% | **592.9 ms** | 1884.9 ms | **826.1 MB** | 0.371 | `144 / 6` |
| `offline_oracle_upper_bound` *(ref)* | 59.3% `[51.3, 66.9]` | 100.0% | 59.3% | 604.1 ms | 1539.5 ms | 1005.7 MB | <0.001 | `62 / 27 (+61 abstain)` |

**Key Empirical Takeaways**:
1. The neural quality predictor achieves strong held-out discrimination (**ROC-AUC = 0.7851**, **Accuracy = 71.0%**), and confidence-based abstention lifts answered-query accuracy from **46.7% -> 65.5%** (`57 / 87`).
2. Because `qwen2.5:1.5b` outperforms `0.5b` on most reasoning tasks, conservative balanced routing matches `Always 1.5B` (`46.7%`) while shifting 10 queries to `0.5b`. Under `latency_first` and `memory_first` policies, the router shifts `46%` to `96%` of queries onto `0.5b`, cutting mean latency up to **62%** and private RAM up to **44%**.
3. On this `n=150` test split, `query_length_heuristic_160` scored slightly higher (`51.3%`, McNemar `p = 0.119` — statistically indistinguishable within small-sample confidence bounds). None of the learned models achieve statistically significant aggregate accuracy dominance over `Always 1.5B` (`p > 0.05` on all non-abstaining policies), underscoring that local routing on this 2-model pool primarily unlocks **latency/memory efficiency** and **selective abstention** rather than beating a stronger base model on raw accuracy alone.

## 5. Validation Ablation Study (`n = 300` Validation Obs)

| Ablation | Input Dim | Params | ROC-AUC | Cal ECE | Latency MAE | Memory MAE | Balanced E2E Acc | Selected Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical_only_plus_cand` | 30 | 6,467 | 0.7267 | 0.1008 | 222.4 ms | 91.0 MB | 58.00% | 707.5 ms |
| `semantic_only_plus_cand` | 395 | 29,827 | **0.7723** | 0.0881 | 226.9 ms | **77.6 MB** | 56.67% | 597.1 ms |
| `lexical_semantic_cand` | 414 | 31,043 | 0.7406 | 0.0757 | 233.5 ms | 98.7 MB | 57.33% | 724.2 ms |
| `single_task_quality_only` | 424 | 31,683 | 0.7323 | **0.0710** | 398.7 ms | 335.3 MB | 57.33% | 725.4 ms |
| `all_features_multitask` *(selected)* | 424 | 31,683 | 0.7578 | 0.0795 | **203.9 ms** | 108.5 MB | 57.33% | 724.2 ms |
| `tfidf_svd_64_multitask` | 104 | 11,203 | 0.7254 | 0.0759 | 228.0 ms | 94.2 MB | **58.00%** | **571.7 ms** |

Notice that multi-task training outperforms single-task training across **all three targets** (`ROC-AUC 0.7323 -> 0.7578`, `Latency MAE 398.7 -> 203.9 ms`, `Memory MAE 335.3 -> 108.5 MB`), and that `TfidfSvd` provides a viable ultra-low-memory alternative when transformer embedding overhead (`~280–314 MB` RSS) cannot be tolerated.

---

## 7. Phase 4 Live Orchestration Results (Separate Independent Workload)

For Phase 4 end-to-end live orchestration experiments (`results/live_smoke_v4` and the controlled 30-query pilot `results/live_benchmark_v4` on the leakage-free `datasets/benchmarks/live_eval_v4.jsonl` workload), see [docs/LIVE_BENCHMARKS.md](LIVE_BENCHMARKS.md). The frozen Phase 3 artifacts in `models/router/v1/` and held-out Phase 3 results above remain unmodified.

---

## 8. Phase 5 Adaptive Verification, Recovery & Cache Benchmarks

For Phase 5 staged experiments (`results/adaptive_smoke_v5` and frozen 36-query × 7-strategy evaluation `results/adaptive_eval_v5` over leakage-free `adaptive_v5.0.0`), including component ablations (`small_first_verified` vs `small_first_fallback` vs `neural_residency_fallback` vs `adaptive`), verification confusion (`100%` precision across decisive `VERIFIED`/`INVALID` verdicts), and held-out adversarial semantic cache evaluation (`0.0%` false reuse across 10 traps), see [docs/ADAPTIVE_BENCHMARKS.md](ADAPTIVE_BENCHMARKS.md).

Interactive inspection of all Phase 1–5 recorded summaries and pre-rendered diagnostic PNG/SVG charts (plus live sanitized Phase 6 telemetry, Playwright E2E results, and HTTP vs CLI measurements) is available in the `Experiments & Benchmarks` view of the Phase 6 dashboard and documented in [docs/WEB_APPLICATION_TESTING.md](WEB_APPLICATION_TESTING.md).
