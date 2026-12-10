# RouteMind Phase 4 Live Orchestration Benchmark Summary

- **Items per policy**: 10
- **Randomized Policy Order**: `['latency_first', 'always_1.5b', 'always_0.5b', 'memory_first', 'resource_aware_heuristic', 'switching_aware', 'balanced', 'query_length_heuristic']`

| Policy | E2E Acc (95% CI) | Answered Acc | Cov | Mean Total Lat | P95 Total Lat | Mean Inference | Mean Switch | Mean Priv RAM | Switches | Selections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `latency_first` | 90.0% [59.6, 98.2] | 90.0% | 100% | 3945.2 ms | 14714.0 ms | 462.6 ms | 1946.1 ms | 1094.9 MB | 2 | `{'qwen2.5:0.5b': 4, 'qwen2.5:1.5b': 6}` |
| `always_1.5b` | 90.0% [59.6, 98.2] | 90.0% | 100% | 1407.7 ms | 4816.0 ms | 725.6 ms | 628.3 ms | 1359.3 MB | 0 | `{'qwen2.5:1.5b': 10}` |
| `always_0.5b` | 90.0% [59.6, 98.2] | 90.0% | 100% | 1037.1 ms | 4085.4 ms | 376.5 ms | 619.8 ms | 727.6 MB | 0 | `{'qwen2.5:0.5b': 10}` |
| `memory_first` | 90.0% [59.6, 98.2] | 90.0% | 100% | 2510.6 ms | 7892.9 ms | 436.1 ms | 1990.1 ms | 781.4 MB | 2 | `{'qwen2.5:0.5b': 9, 'qwen2.5:1.5b': 1}` |
| `resource_aware_heuristic` | 90.0% [59.6, 98.2] | 90.0% | 100% | 19110.4 ms | 32647.0 ms | 17662.1 ms | 660.9 ms | 1359.5 MB | 0 | `{'qwen2.5:1.5b': 10}` |
| `switching_aware` | 90.0% [59.6, 98.2] | 90.0% | 100% | 18641.6 ms | 36794.7 ms | 15593.4 ms | 2197.1 ms | 1360.2 MB | 0 | `{'qwen2.5:1.5b': 10}` |
| `balanced` | 90.0% [59.6, 98.2] | 90.0% | 100% | 9369.5 ms | 29565.2 ms | 5041.1 ms | 4009.7 ms | 1288.6 MB | 2 | `{'qwen2.5:1.5b': 9, 'qwen2.5:0.5b': 1}` |
| `query_length_heuristic` | 90.0% [59.6, 98.2] | 90.0% | 100% | 19573.8 ms | 42060.9 ms | 13001.3 ms | 5945.9 ms | 1156.2 MB | 3 | `{'qwen2.5:1.5b': 7, 'qwen2.5:0.5b': 3}` |

## Specialized Workloads
```json
{
  "cold_vs_warm": {
    "cold_start_total_ms": 12704.295300063677,
    "warm_repeat_mean_ms": 2207.6189999546236
  },
  "cache_hit_vs_miss": {
    "uncached_routing_ms": 141.28450001589954,
    "cached_routing_ms": 11.529000010341406
  },
  "concurrent_queue_delays_ms": [
    15508.1,
    15131.55,
    1.49
  ],
  "concurrent_statuses": [
    "completed",
    "completed",
    "completed"
  ]
}
```
