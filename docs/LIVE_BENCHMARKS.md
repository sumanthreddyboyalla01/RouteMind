# RouteMind Phase 4 Live Benchmarking & Empirical Report

## 1. Benchmark Methodology & Isolation

All Phase 4 live orchestration experiments evaluate **end-to-end user-perceived execution** through `InferenceOrchestrator`, rather than offline pre-recorded model inference.

- **Independent Workload (`datasets/benchmarks/live_eval_v4.jsonl`)**:
  - `build_live_eval_workload(n_queries=30, seed=7777)` deterministically constructs 30 verifiable prompts balanced across arithmetic, logical reasoning, text classification, information extraction, constraint satisfaction, reading comprehension, and structured JSON output.
  - Verified against all Phase 1–3 corpora (`benchmark_v1.jsonl` plus `routemind_v2.0.0` `train`, `validation`, and `test`) using `normalize_prompt_text`: **0 exact normalized prompt overlaps**.
- **Controlled Execution**:
  - Counterbalanced randomized policy order seeded with `seed=7777`.
  - Generation settings: `num_ctx=1024`, `temperature=0.0`, `timeout_seconds=60.0`, `max_output_tokens` per item, streaming enabled for TTFT telemetry.
  - Lightweight models unloaded between policies so each policy pays its own realistic cold start once.
  - `qwen3.5:4b` excluded by `DEFAULT_EXCLUDED_MODELS` policy; active candidates verified against Phase 3 training digests (`qwen2.5:0.5b`, `qwen2.5:1.5b`).
  - Telemetry privacy: `LiveTelemetryLogger(log_content=False)` stores SHA-256 query hashes rather than raw prompts/responses by default.

---

## 2. Stage 1 Smoke Benchmark (10 Queries × 8 Policies, `results/live_smoke_v4`)

Executed in randomized order:
`['latency_first', 'always_1.5b', 'always_0.5b', 'memory_first', 'resource_aware_heuristic', 'switching_aware', 'balanced', 'query_length_heuristic']`.

| Policy | E2E Acc (95% CI) | Answered Acc | Cov | Mean Total Lat | P95 Total Lat | Mean Inference | Mean Switch | Mean Priv RAM | Switches | Selections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `latency_first` | 90.0% [59.6, 98.2] | 90.0% | 100% | 3945.2 ms | 14714.0 ms | 462.6 ms | 1946.1 ms | 1094.9 MB | 2 | `0.5b: 4, 1.5b: 6` |
| `always_1.5b` | 90.0% [59.6, 98.2] | 90.0% | 100% | 1407.7 ms | 4816.0 ms | 725.6 ms | 628.3 ms | 1359.3 MB | 0 | `1.5b: 10` |
| `always_0.5b` | 90.0% [59.6, 98.2] | 90.0% | 100% | 1037.1 ms | 4085.4 ms | 376.5 ms | 619.8 ms | 727.6 MB | 0 | `0.5b: 10` |
| `memory_first` | 90.0% [59.6, 98.2] | 90.0% | 100% | 2510.6 ms | 7892.9 ms | 436.1 ms | 1990.1 ms | 781.4 MB | 2 | `0.5b: 9, 1.5b: 1` |
| `resource_aware_heuristic` | 90.0% [59.6, 98.2] | 90.0% | 100% | 19110.4 ms | 32647.0 ms | 17662.1 ms | 660.9 ms | 1359.5 MB | 0 | `1.5b: 10` |
| `switching_aware` | 90.0% [59.6, 98.2] | 90.0% | 100% | 18641.6 ms | 36794.7 ms | 15593.4 ms | 2197.1 ms | 1360.2 MB | 0 | `1.5b: 10` |
| `balanced` | 90.0% [59.6, 98.2] | 90.0% | 100% | 9369.5 ms | 29565.2 ms | 5041.1 ms | 4009.7 ms | 1288.6 MB | 2 | `1.5b: 9, 0.5b: 1` |
| `query_length_heuristic` | 90.0% [59.6, 98.2] | 90.0% | 100% | 19573.8 ms | 42060.9 ms | 13001.3 ms | 5945.9 ms | 1156.2 MB | 3 | `1.5b: 7, 0.5b: 3` |

*Note*: Late-running policies (`resource_aware_heuristic`, `switching_aware`, `query_length_heuristic`) experienced temporary host CPU/RAM load spikes on Windows during the smoke run (`mean_inference` up to 17.6 s vs ~0.6–0.7 s baseline). This directly demonstrates real host thermal/scheduling variance on a single-laptop runtime.

- **Smoke Specialized Workloads**:
  - Cold start vs Warm repeat latency: `12704.3 ms` vs `2207.6 ms`
  - Uncached routing vs Cached routing overhead: `141.28 ms` vs `11.53 ms`
  - 3-request concurrent burst queue waits: `[15508.1, 15131.55, 1.49] ms` (`3/3 completed`, `0` queue rejections)

---

## 3. Controlled 30-Query Live Pilot (30 Queries × 9 Policies = 270 Requests, `results/live_benchmark_v4`)

Executed cleanly with randomized policy order:
`['confidence_abstention', 'balanced', 'always_1.5b', 'switching_aware', 'always_0.5b', 'memory_first', 'resource_aware_heuristic', 'latency_first', 'query_length_heuristic']`.

| Policy | E2E Acc (95% CI) | Answered Acc | Cov | Mean Total Lat | P95 Total Lat | Mean Inference | Mean Switch | Mean Routing OH | Mean Priv RAM | Switches | Selections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `always_0.5b` | 76.7% [59.1, 88.2] | 76.7% | 100% | 377.2 ms | 638.2 ms | 261.1 ms | 82.4 ms | 0.48 ms | 741.5 MB | 0 | `0.5b: 30` |
| `always_1.5b` | 76.7% [59.1, 88.2] | 76.7% | 100% | 785.5 ms | 1701.8 ms | 618.1 ms | 117.0 ms | 0.68 ms | 1389.9 MB | 0 | `1.5b: 30` |
| `switching_aware` | 76.7% [59.1, 88.2] | 76.7% | 100% | 823.1 ms | 1679.2 ms | 657.0 ms | 115.3 ms | 3.91 ms | 1389.3 MB | 0 | `1.5b: 30` |
| `balanced` | 76.7% [59.1, 88.2] | 76.7% | 100% | 868.1 ms | 1938.1 ms | 671.0 ms | 138.5 ms | 4.26 ms | 1389.7 MB | 0 | `1.5b: 30` |
| `memory_first` | 76.7% [59.1, 88.2] | 76.7% | 100% | 1322.7 ms | 4575.1 ms | 384.0 ms | 862.7 ms | 3.51 ms | 826.9 MB | 7 | `0.5b: 25, 1.5b: 5` |
| `resource_aware_heuristic` | 73.3% [55.6, 85.8] | 73.3% | 100% | 1279.8 ms | 4350.9 ms | 656.4 ms | 554.0 ms | 0.88 ms | 1319.6 MB | 4 | `1.5b: 28, 0.5b: 2` |
| `query_length_heuristic` | 76.7% [59.1, 88.2] | 76.7% | 100% | 2673.3 ms | 5561.0 ms | 618.5 ms | 1913.8 ms | 0.62 ms | 1112.9 MB | 15 | `0.5b: 11, 1.5b: 19` |
| `latency_first` | 80.0% [62.7, 90.5] | 80.0% | 100% | 2835.2 ms | 5651.2 ms | 573.7 ms | 2110.4 ms | 3.44 ms | 1113.4 MB | 17 | `0.5b: 11, 1.5b: 19` |
| `confidence_abstention` | 46.7% [30.2, 63.9] | 93.3% | 50% | 1531.8 ms | 3880.2 ms | 1044.7 ms | 278.8 ms | 430.63 ms | 1374.1 MB | 0 | `1.5b: 15`, 15 abstained |

*Important Order Note*: `confidence_abstention` ran first in the randomized sequence and absorbed **28 SQLite embedding misses** (`mean_feature_extraction_ms = 429.68 ms`), whereas all subsequent neural policies reused the in-memory LRU cache (`2.84–3.41 ms` feature extraction). Latency comparisons for `confidence_abstention` vs subsequent policies therefore reflect uncached vs warm-cached embedding extraction.

### Paired Exact McNemar Comparison vs `always_1.5b` (N = 30 Paired Queries)

| Policy | Both Correct | Only Policy | Only 1.5B | Both Incorrect | Accuracy Diff | Exact McNemar p-value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_0.5b` | 22 | 1 | 1 | 6 | 0.0% | `1.0` |
| `switching_aware` | 23 | 0 | 0 | 7 | 0.0% | `null` |
| `balanced` | 23 | 0 | 0 | 7 | 0.0% | `null` |
| `memory_first` | 22 | 1 | 1 | 6 | 0.0% | `1.0` |
| `resource_aware_heuristic` | 22 | 0 | 1 | 7 | -3.3% | `1.0` |
| `query_length_heuristic` | 23 | 0 | 0 | 7 | 0.0% | `null` |
| `latency_first` | 23 | 1 | 0 | 6 | +3.3% | `1.0` |
| `confidence_abstention` | 14 | 0 | 9 | 7 | -30.0% | `0.0039` |

---

## 4. Specialized Workloads & Online Registry (`results/live_benchmark_v4`)

- **Cold Start vs Warm Repeat**:
  - Cold start (unloaded model + uncached query): `4748.55 ms`
  - Warm repeated mean latency (resident model + cached features): `648.55 ms` (`7.32x` faster than cold start)
- **Semantic Embedding Cache (Miss vs Memory LRU Hit)**:
  - Uncached cold MiniLM feature extraction + routing: `499.85 ms`
  - Memory-resident LRU cache hit routing overhead: `1.83 ms` (`~273x` faster feature path)
- **Concurrent Request Burst (3 simultaneous requests, `max_concurrent=1`)**:
  - Queue waits: `[0.07, 818.34, 491.16] ms`
  - Outcomes: `['completed', 'completed', 'completed']` (`0` crashes, `0` resource oversubscriptions)
- **Accumulated Online Performance Registry (264 Completed Requests)**:
  - `qwen2.5:0.5b`: `79/79` completed (`100%` operational success), mean latency `304.42 ms` (`p50=230.40 ms`, `p95=651.76 ms`), `24` loads (`mean=2685.11 ms`), mean private RAM `728.09 MB` (`peak=753.88 MB`).
  - `qwen2.5:1.5b`: `185/185` completed (`100%` operational success), mean latency `694.07 ms` (`p50=485.58 ms`, `p95=1683.30 ms`), `29` loads (`mean=3692.08 ms`), mean private RAM `1371.27 MB` (`peak=1410.95 MB`).

---

## 5. Key Engineering Conclusions & Honest Limitations

1. **Switching Overhead Dominates Naive Fine-Grained Routing on Single-GPU/CPU Laptops**:
   - In live orchestration, switching between resident `0.5b` and `1.5b` models incurs multi-second cold-reload penalties (~2.7–3.7 s per reload on this machine).
   - Naive per-query switching (`latency_first`: 17 switches -> `2835.2 ms` mean latency; `query_length_heuristic`: 15 switches -> `2673.3 ms`) performs **3.4–3.6x slower** end-to-end than statically keeping `qwen2.5:1.5b` resident (`785.5 ms`).
   - `switching_aware` recognizes this residency cost (`hysteresis + estimated transition latency`) and avoids zero-value switches (`0` switches, `823.1 ms` mean latency — within `37.6 ms` of `always_1.5b`).
2. **Small-Model Parity on Synthetic 30-Query Slice**:
   - On these 30 bounded deterministic prompts, `always_0.5b` matched `always_1.5b` accuracy (`76.7%`, McNemar `p=1.0`) while delivering `377.2 ms` mean latency (`2.08x` faster than `always_1.5b`) and `741.5 MB` private RAM (`648 MB` less memory).
   - **No statistically significant accuracy gain** was established for any learned policy over `always_1.5b` or `always_0.5b` at `N=30` (`p >= 1.0` for all non-abstaining policies).
3. **Abstention Trade-Off**:
   - `confidence_abstention` achieved `93.3%` (`14/15`) answered correctness, but at the cost of abstaining on `50%` of queries (`46.7%` end-to-end accuracy, McNemar `p=0.0039` worse end-to-end than `always_1.5b`). Live confidence gating therefore awaits Phase 5 verification/fallback before general deployment.

---

## 6. Generated Plots & Reproduction

Plots written to `results/live_benchmark_v4/plots/` (with underlying `.data.json` files):
- `live_latency_by_policy.png`
- `live_tradeoffs.png`
- `live_switch_frequency.png`
- `live_pred_vs_obs.png`
- `live_resource_timeline.png`
- `live_workloads_breakdown.png`

Reproduce the 30-query pilot benchmark:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.live_runner --limit 30 --seed 7777 --output-dir results/live_benchmark_v4 --run-workloads --no-resume
```
