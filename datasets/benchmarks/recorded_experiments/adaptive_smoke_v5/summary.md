# RouteMind Phase 5 Adaptive Verification, Caching & Fallback Benchmark Summary

- **Items per policy**: 9
- **Warm embedding cache before policy timing**: `True`
- **Randomized Policy Order**: `['small_first_fallback', 'always_0.5b', 'always_1.5b', 'adaptive']`

| Policy | Init Acc | Final E2E Acc (95% CI) | Pure-LLM E2E | Cov | Recovered/Dmg | Mean Lat | P95 Lat | Mean Verif | Mean Priv RAM | Switches | Sources |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `small_first_fallback` | 37.5% | 71.4% [35.9, 91.8] | 71.4% | 100% | +2/-0 | 2154.2 ms | 8010.3 ms | 1.15 ms | 738.0 MB | 0 | `{'llm_initial': 9}` |
| `always_0.5b` | 71.4% | 71.4% [35.9, 91.8] | 71.4% | 100% | +0/-0 | 1191.3 ms | 4370.4 ms | N/A | 728.4 MB | 0 | `{'llm_initial': 9}` |
| `always_1.5b` | 71.4% | 71.4% [35.9, 91.8] | 71.4% | 100% | +0/-0 | 2606.9 ms | 6138.1 ms | N/A | 1362.1 MB | 0 | `{'llm_initial': 9}` |
| `adaptive` | 25.0% | 71.4% [35.9, 91.8] | 71.4% | 100% | +3/-0 | 10514.8 ms | 40914.7 ms | 0.83 ms | 864.4 MB | 2 | `{'llm_initial': 7, 'llm_fallback': 2}` |
