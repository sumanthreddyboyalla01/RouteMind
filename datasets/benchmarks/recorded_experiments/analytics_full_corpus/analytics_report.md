# RouteMind Phase 2 Cross-Model Empirical Analytics

## 1. Model Accuracy, Latency, Throughput & Resource Comparison

| Model | Evaluable / Total | Accuracy (95% Wilson CI) | Success Rate | Failure Rate | Mean Latency | Median Latency | P95 Latency (n) | Mean Tok/s | Mean TTFT | Mean Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:0.5b` | 1017/1017 | 41.5% [38.5%, 44.5%] | 100.0% | 0.0% | 2059.78 ms | 339.97 ms | 5150.52 ms (n=1017) | 50.41 tok/s | 1141.00 ms | 11751.61 MB |
| `qwen2.5:1.5b` | 1017/1017 | 53.6% [50.5%, 56.6%] | 100.0% | 0.0% | 1052.16 ms | 460.30 ms | 2607.56 ms (n=1017) | 33.88 tok/s | 589.85 ms | 12787.77 MB |

- **Pareto Frontier Models (Quality vs. Latency vs. Memory)**: `qwen2.5:0.5b`, `qwen2.5:1.5b`

## 2. Pairwise Model Disagreement & Complementary Error Analysis

| Model A | Model B | Comparable Queries | Both Correct | Only A Correct | Only B Correct | Both Wrong | Disagreement Rate | Complementary Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:0.5b` | `qwen2.5:1.5b` | 1017 | 348 | 74 | 197 | 398 | 26.6% | 60.9% |

## 3. Offline Oracle-Routing Upper Bound
> **Important**: Offline oracle upper bound using known experimental outcomes; NOT an implemented intelligent router.

- **Comparable Queries**: 1017
- **Routable (>=1 Feasible Correct Model)**: 619 (Observed coverage: 60.9%)
- **Abstain (No Correct Model)**: 398 (Abstention frequency: 39.1%)
- **Full-Workload Oracle Policy Accuracy (with fallback)**: 60.9% (95% CI: [57.8%, 63.8%])
- **Oracle Answered-Only Accuracy / Mean / Median Latency**: 100.0% / 659.20 ms / 376.83 ms
- **Oracle Attempted (with Fallback) Mean / Median Latency**: 562.14 ms / 350.21 ms
- **Oracle Selections (Answered-Only)**: `{'qwen2.5:1.5b': 270, 'qwen2.5:0.5b': 349}`
- **Oracle Selections (With Fallback)**: `{'qwen2.5:1.5b': 403, 'qwen2.5:0.5b': 614}`

## 4. Generated Visualizations
- `accuracy_vs_latency`: `results\analytics_full_corpus\plots\accuracy_vs_latency.svg`
- `category_accuracy`: `results\analytics_full_corpus\plots\category_accuracy.svg`
- `dataset_distribution`: `results\analytics_full_corpus\plots\dataset_distribution.svg`
- `latency_vs_prompt_length`: `results\analytics_full_corpus\plots\latency_vs_prompt_length.svg`
