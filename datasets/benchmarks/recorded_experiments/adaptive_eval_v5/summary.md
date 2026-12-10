# RouteMind Phase 5 Adaptive Verification, Caching & Fallback Benchmark Summary

- **Items per policy**: 36
- **Warm embedding cache before policy timing**: `True`
- **Randomized Policy Order**: `['small_first_fallback', 'always_1.5b', 'switching_aware', 'neural_residency_fallback', 'always_0.5b', 'adaptive', 'small_first_verified']`

| Policy | Init Acc | Final E2E Acc (95% CI) | Pure-LLM E2E | Cov | Recovered/Dmg | Mean Lat | P95 Lat | Mean Verif | Mean Priv RAM | Switches | Sources |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `small_first_fallback` | 50.0% | 71.4% [52.9, 84.7] | 71.4% | 100% | +6/-0 | 1280.6 ms | 3404.4 ms | 1.28 ms | 763.1 MB | 0 | `{'llm_retry': 6, 'llm_initial': 30}` |
| `always_1.5b` | 75.0% | 75.0% [56.6, 87.3] | 75.0% | 100% | +0/-0 | 1238.3 ms | 3630.1 ms | N/A | 1395.0 MB | 0 | `{'llm_initial': 36}` |
| `switching_aware` | 71.4% | 71.4% [52.9, 84.7] | 71.4% | 100% | +0/-0 | 1413.9 ms | 4080.7 ms | N/A | 1323.5 MB | 1 | `{'llm_initial': 36}` |
| `neural_residency_fallback` | 57.1% | 78.6% [60.5, 89.8] | 78.6% | 100% | +6/-0 | 2671.5 ms | 7817.8 ms | 1.25 ms | 1290.4 MB | 4 | `{'llm_initial': 32, 'llm_fallback': 3, 'llm_retry': 1}` |
| `always_0.5b` | 67.9% | 67.9% [49.3, 82.1] | 67.9% | 100% | +0/-0 | 700.4 ms | 1923.5 ms | N/A | 744.8 MB | 0 | `{'llm_initial': 36}` |
| `adaptive` | 50.0% | 75.0% [56.6, 87.3] | 75.0% | 100% | +7/-0 | 2681.4 ms | 6816.6 ms | 1.24 ms | 1234.8 MB | 5 | `{'llm_retry': 3, 'llm_initial': 29, 'llm_fallback': 4}` |
| `small_first_verified` | 67.9% | 67.9% [49.3, 82.1] | 67.9% | 100% | +0/-0 | 738.9 ms | 2157.7 ms | 0.74 ms | 747.1 MB | 0 | `{'llm_initial': 36}` |
