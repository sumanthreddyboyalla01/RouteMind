# RouteMind Phase 7 Final Evaluation & Research Positioning

**Protocol**: `protocol_v7.0.0` ([EXPERIMENT_PROTOCOL.md](file:///d:/Project2/docs/EXPERIMENT_PROTOCOL.md))  
**Dataset**: `routemind_final_v7_eval.jsonl` (`99` stratified independent queries: `90` objectively evaluable + `9` unsupported open-ended × `7` strategies = **`693` live CPU inferences**)  
**Artifact Directory**: [results/phase7_final_eval/](file:///d:/Project2/results/phase7_final_eval/summary.json)

---

## 1. Frozen Paired Benchmark Results (`n = 99` total / `90` objective)

All strategies ran cleanly in counterbalanced order (`always_1.5b`, `always_0.5b`, `neural_residency_fallback`, `small_first_same_retry`, `resident_first`, `switching_aware_v2`, `query_length_heuristic`) with model unloads between policies, response caching disabled, `num_ctx=1024`, `temperature=0.0`, `100%` completion rate (`0` timeouts/errors):

| Strategy | Pure-LLM E2E Acc (95% Wilson CI) | Mean Latency (ms) | Median / P95 Lat (ms) | Mean Priv RAM (MB) | Switches | Recovered / Damaged | Pareto Optimal |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`always_0.5b`** | **10.0%** `[5.4%, 17.9%]` | **628.66** | `485.2 / 1,720.1` | **773.42** | `0` | `0 / 0` | **Yes** |
| `resident_first` | `10.0%` `[5.4%, 17.9%]` | `633.91` | `492.4 / 1,763.6` | `773.89` | `0` | `0 / 0` | No (dominated by `always_0.5b`) |
| **`small_first_same_retry`** | **15.6%** `[9.5%, 24.4%]` | **937.39** | `649.4 / 3,205.7` | **783.67** | **`0`** | **`+8 / 0`** | **Yes** |
| `query_length_heuristic` | `15.6%` `[9.5%, 24.4%]` | `1,952.44` | `894.8 / 4,777.3` | `944.38` | `18` | `0 / 0` | No (dominated) |
| **`switching_aware_v2`** | **17.8%** `[11.3%, 26.9%]` | `1,516.95` | `720.3 / 4,855.0` | **794.54** | `12` | **`+10 / 0`** | **Yes** |
| **`neural_residency_fallback`** | **28.9%** `[20.5%, 39.0%]` | `2,848.29` | `2,167.4 / 7,835.5` | `1,258.50` | `17` | **`+6 / 0`** | **Yes** |
| **`always_1.5b`** | **38.9%** `[29.5%, 49.2%]` | `1,341.99` | `900.4 / 3,680.0` | `1,453.74` | `0` | `0 / 0` | **Yes** |
| *`offline_oracle` [Non-deployable]* | *38.9%* `[29.5%, 49.2%]` | *652.17* | — | *985.19* | — | *0 / 26* | *Upper bound* |

*Note*: Across `n=90` matched objective pairs of `always_0.5b` vs `always_1.5b`, `both_correct=9`, `only_1.5b_correct=26`, `only_0.5b_correct=0`, `both_incorrect=55` (`qwen2.5:0.5b` lost ground steeply on harder Phase 7 multi-step/code-trace tasks compared to `1.5b`).

---

## 2. Paired Hypothesis Tests & Confidence Intervals

- **Exact McNemar vs `always_1.5b`**:
  - `always_0.5b`: `-28.9 pp`, `p = 2.98e-8` (non-inferiority `[-38.9, -20.0] pp` rejected vs `-5.0 pp` margin)
  - `small_first_same_retry`: `-23.3 pp`, `p = 4.92e-5`
  - `switching_aware_v2`: `-21.1 pp`, `p = 0.000157`
  - `neural_residency_fallback`: `-10.0 pp`, `p = 0.0225` (with `-209.4 MB` private RAM `95% CI [-265.2, -158.8]`)
- **Exact McNemar vs `always_0.5b`**:
  - `small_first_same_retry`: `+5.6 pp` (`6` vs `1`, `p = 0.125`, zero model switches, `+8` verified recoveries / `0` damaged)
  - `switching_aware_v2`: `+7.8 pp` (`8` vs `1`, `p = 0.0391`, `-659 MB` vs `1.5b`)
  - `neural_residency_fallback`: **`+18.9 pp`** (`18` vs `1`, **`p = 0.000076`**)

---

## 3. Hypotheses Outcome Summary (H1–H6)

| Hypothesis | Verdict | Empirical Evidence |
|---|---|---|
| **H1 (Residency & Collapse Fix)** | **Supported (Trade-off)** | `switching_aware_v2` eliminated static `1.5B` collapse (`87/99` on `0.5B`), cutting private RAM `-659 MB` vs `always_1.5b`, at cost of `-21.1 pp` accuracy. |
| **H2 (Bounded Same-Model Recovery)** | **Supported** | Zero-switch `small_first_same_retry` achieved **`+8 / 0`** clean recoveries (`+5.6 pp` over `0.5B`); `neural_residency_fallback` added **`+6 / 0`**. |
| **H3 (Non-Inferiority vs `1.5B`)** | **Not Established (`Δ < −5.0 pp`)** | Pre-registered margin `Δ ≥ −5.0 pp` was **not met**: `always_0.5b`, `small_first_same_retry` (`[−33.3, −13.3] pp`), and `switching_aware_v2` (`[−31.1, −11.1] pp`) show loss beyond `−5.0 pp`; `neural_residency_fallback` (`[−17.8, −2.2] pp`) fails non-inferiority while overlapping `−5.0 pp`. |
| **H4 (Exact Cache Latency)** | **Supported** | Exact verified repeats scaled mean latency cleanly (`272.2 ms` @ `0%` -> `76.0 ms` @ `75%`; `~0.93 ms` cache hit) while rejecting `INVALID` arithmetic caches. |
| **H5 (Honest Verification Boundaries)** | **Supported** | Format/math verifiers rejected wrong outputs; ungrounded open-ended claims were never falsely stamped `VERIFIED` (`unsupported_honest_rate=100%` on single-pass baselines). |
| **H6 (Neural Router Value)** | **Mixed / Nuanced** | `neural_residency_fallback` (`28.9%`) outperformed `query_length_heuristic` (`15.6%`) by `+13.3 pp` with similar switches (`17` vs `18`). However, **TfidfSvd (`64-d`) & Lexical MLPs outperformed heavy MiniLM** on frozen Phase 3 predictive AUC (`0.8022` vs `0.7851`). |

---

## 4. Recommended Policy Selection Matrix

- **Highest Accuracy**: `always_1.5b` (`38.9%`, `1,342 ms`, `1,454 MB`)
- **Lowest Latency & Lowest RAM**: `always_0.5b` (`628.7 ms`, `773.4 MB`, `10.0%`)
- **Best Balanced Tight-RAM Reliability**: `small_first_same_retry` (`783.7 MB`, `937.4 ms`, `0` switches, `15.6%` pure-LLM / `+8` zero-damage recoveries) or `switching_aware_v2` (`794.5 MB`, `17.8%`)
- **Best Accuracy Under Moderate RAM Cap (<1.3 GB)**: `neural_residency_fallback` (`28.9%`, `1,258.5 MB`, `+18.9 pp` vs `0.5B`)
- **Repeated Query Workloads**: Any verified policy with `use_exact_response_cache=True` (`~0.9–1.0 ms` memory hits on eligible prompts)

---

## 5. Literature & Prior Systems Positioning (Task W)

- **RouteLLM** (*Ong et al., 2024*) frames binary/multi-LLM routing using preference win-rates (often GPT-4/Mixtral-scale API pairs). RouteMind adopts pairwise/candidate quality-prediction concepts locally on resource-constrained CPU weights (`0.5B` vs `1.5B`) and extends prediction to **multi-task latency and process-tree private RAM regression** paired with real residency switching penalties.
- **FrugalGPT** (*Chen et al., 2023*) popularized cascading and learned scoring functions across paid LLM endpoints. RouteMind adapts local cascade mechanics via **budgeted `FallbackController` + deterministic domain verifiers** instead of learned LLM judges, and demonstrates empirically that **when cascade escalation requires cold-loading another LLM on CPU, switching tax (`2.7–3.7s`) shifts the optimal policy toward same-model retry (`0` switches) or static `1.5B`**.
- **No Unfounded Novelty Claims**: RouteMind does not claim to have invented model routing, semantic caching, or cascade verification; its contribution is an audited, end-to-end local systems implementation exposing real trade-offs under 16 GB CPU memory bounds.

Diagnostic Plots: [results/phase7_final_eval/plots/](file:///d:/Project2/results/phase7_final_eval/plots/01_final_accuracy_comparison.png)

---

## 6. Phase 8 Experimental Integrity Audit & Reconciliation (`v1.0.0`)

Audited directly against raw records ([results/phase7_final_eval/records.jsonl](file:///d:/Project2/results/phase7_final_eval/records.jsonl)) and `benchmarks/phase7_stats.py` without modifying original experimental numbers:

### A. Evaluation Subset Disclosure
- `routemind_final_v7_eval.jsonl` contains `198` total items (`180` objective + `18` open-ended). Under CPU execution-time bounds, Phase 7 executed a **stratified `99`-query subset** (`90` objectively evaluable + `9` unsupported open-ended items, `seed=7200`, `693` policy runs). The remaining 99 items remain unbenchmarked reserve items; claims apply to the tested 99-item stratified subset.

### B. Non-Inferiority Nuance vs Pre-Registered Margin (`Δ ≥ −5.0 pp`)
- **Non-inferiority NOT established (`CI_low < −5.0 pp`)**: Holds for every non-`1.5B` policy tested.
- **Accuracy loss strictly beyond `−5.0 pp` supported (`CI_high < −5.0 pp`)**: Proven for `always_0.5b` (`[−38.89, −20.00] pp`), `resident_first` (`[−38.89, −20.00] pp`), `query_length_heuristic` (`[−32.22, −14.44] pp`), `small_first_same_retry` (`[−33.33, −13.33] pp`), and `switching_aware_v2` (`[−31.11, −11.11] pp`).
- **Distinction for `neural_residency_fallback`**: `delta = −10.00 pp`, **`95% CI = [−17.78, −2.22] pp`**. Non-inferiority is **not established** (`−17.78 < −5.0`) and static `1.5B` is superior (`p_raw = 0.0225`), **yet accuracy loss strictly worse than `−5.0 pp` across the full confidence interval is also NOT conclusively established** because the upper bound `−2.22 pp` lies inside `[−5.0, 0]`.

### C. Recovery Accounting Equation Verification (`Final = Initial + Recovered − Damaged`)
| Policy (`n=90` Objective) | Within-Run Initial Correct | Recovered (+) | Damaged (−) | Within-Run Final Correct | Check (`Init + Rec − Dmg`) | Independent Static `0.5B` |
|---|---:|---:|---:|---:|---:|---:|
| `always_0.5b` | `9` | `0` | `0` | `9` (`10.0%`) | `9 + 0 − 0 = 9` | `9` (`10.0%`) |
| `resident_first` | `9` | `0` | `0` | `9` (`10.0%`) | `9 + 0 − 0 = 9` | `9` (`10.0%`) |
| `query_length_heuristic` | `14` | `0` | `0` | `14` (`15.6%`) | `14 + 0 − 0 = 14` | `9` (`10.0%`) |
| `small_first_same_retry` | `6` | `8` | `0` | `14` (`15.6%`) | `6 + 8 − 0 = 14` | `9` (`10.0%`) |
| `switching_aware_v2` | `6` | `10` | `0` | `16` (`17.8%`) | `6 + 10 − 0 = 16` | `9` (`10.0%`) |
| `neural_residency_fallback` | `20` | `6` | `0` | `26` (`28.9%`) | `20 + 6 − 0 = 26` | `9` (`10.0%`) |
| `always_1.5b` | `35` | `0` | `0` | `35` (`38.9%`) | `35 + 0 − 0 = 35` | `9` (`10.0%`) |

- **Why Within-Run Initial (`6/90`) Differs from Independent Static `0.5B` (`9/90`)**: Across 3 `text_classification` items (`v7_cls_eval_03`, `v7_cls_eval_12`, `v7_cls_eval_16`), `always_0.5b` (`verification_mode="none"`) succeeded while `small_first_same_retry` Attempt 1 failed initial label verification (2 of those 3 plus 6 additional items recovered on Attempt 2, giving `6 + 8 - 0 = 14` final vs `9` static).

### D. Confirmatory vs Exploratory Multiple-Comparison Table (Holm-Bonferroni)
| Comparison (`n=90` Paired) | Raw McNemar p | Holm-Adjusted (In-Family) | Holm-Adjusted (All 10 Pairs) | Protocol Classification |
|---|---:|---:|---:|---|
| `always_0.5b` vs `always_1.5b` | `2.98e-8` | **`0.000000`** | **`0.000000`** | Confirmatory (Significant) |
| `small_first_same_retry` vs `always_1.5b` | `4.92e-5` | **`0.000148`** | **`0.000345`** | Confirmatory (Significant) |
| `switching_aware_v2` vs `always_1.5b` | `0.000157` | **`0.000313`** | **`0.000783`** | Confirmatory (Significant) |
| `neural_residency_fallback` vs `always_1.5b` | `0.022461` | **`0.022461`** | `0.089844` | Family-significant only (`> 0.05` globally) |
| **`neural_residency_fallback` vs `always_0.5b`** | `7.63e-5` | **`0.000305`** | **`0.000458`** | **Confirmatory (Significant +18.9 pp gain)** |
| **`switching_aware_v2` vs `always_0.5b`** | `0.039063` | **`0.117188`** | **`0.117188`** | **Exploratory only (NOT significant post-Holm)** |
| `small_first_same_retry` vs `always_0.5b` | `0.125000` | `0.125000` | `0.125000` | Exploratory (Non-significant `+5.6 pp`) |
| `query_length_heuristic` vs `always_0.5b` | `0.062500` | `0.125000` | `0.125000` | Exploratory (Non-significant `+5.6 pp`) |

### E. Exploratory Label on Phase 7 Embedding Ablation
- The `TfidfSvd` vs `MiniLM` vs `Lexical-Only` comparison in [PERFORMANCE_REPORT.md](file:///d:/Project2/docs/PERFORMANCE_REPORT.md) re-evaluates architectures on the **previously observed Phase 3 held-out test split (`150` queries)**. Therefore it is strictly **exploratory post-hoc architecture analysis**, not a fresh unseen generalization test.
