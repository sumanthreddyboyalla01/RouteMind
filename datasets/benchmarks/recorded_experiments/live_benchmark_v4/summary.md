# RouteMind Phase 4 Live Orchestration Benchmark Summary

- **Items per policy**: 30
- **Randomized Policy Order**: `['confidence_abstention', 'balanced', 'always_1.5b', 'switching_aware', 'always_0.5b', 'memory_first', 'resource_aware_heuristic', 'latency_first', 'query_length_heuristic']`

| Policy | E2E Acc (95% CI) | Answered Acc | Cov | Mean Total Lat | P95 Total Lat | Mean Inference | Mean Switch | Mean Priv RAM | Switches | Selections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `confidence_abstention` | 46.7% [30.2, 63.9] | 93.3% | 50% | 1531.8 ms | 3880.2 ms | 1044.7 ms | 278.8 ms | 1374.1 MB | 0 | `{'qwen2.5:1.5b': 15}` |
| `balanced` | 76.7% [59.1, 88.2] | 76.7% | 100% | 868.1 ms | 1938.1 ms | 671.0 ms | 138.5 ms | 1389.7 MB | 0 | `{'qwen2.5:1.5b': 30}` |
| `always_1.5b` | 76.7% [59.1, 88.2] | 76.7% | 100% | 785.5 ms | 1701.8 ms | 618.1 ms | 117.0 ms | 1389.9 MB | 0 | `{'qwen2.5:1.5b': 30}` |
| `switching_aware` | 76.7% [59.1, 88.2] | 76.7% | 100% | 823.1 ms | 1679.2 ms | 657.0 ms | 115.3 ms | 1389.3 MB | 0 | `{'qwen2.5:1.5b': 30}` |
| `always_0.5b` | 76.7% [59.1, 88.2] | 76.7% | 100% | 377.2 ms | 638.2 ms | 261.1 ms | 82.4 ms | 741.5 MB | 0 | `{'qwen2.5:0.5b': 30}` |
| `memory_first` | 76.7% [59.1, 88.2] | 76.7% | 100% | 1322.7 ms | 4575.1 ms | 384.0 ms | 862.7 ms | 826.9 MB | 7 | `{'qwen2.5:0.5b': 25, 'qwen2.5:1.5b': 5}` |
| `resource_aware_heuristic` | 73.3% [55.6, 85.8] | 73.3% | 100% | 1279.8 ms | 4350.9 ms | 656.4 ms | 554.0 ms | 1319.6 MB | 4 | `{'qwen2.5:1.5b': 28, 'qwen2.5:0.5b': 2}` |
| `latency_first` | 80.0% [62.7, 90.5] | 80.0% | 100% | 2835.2 ms | 5651.2 ms | 573.7 ms | 2110.4 ms | 1113.4 MB | 17 | `{'qwen2.5:0.5b': 11, 'qwen2.5:1.5b': 19}` |
| `query_length_heuristic` | 76.7% [59.1, 88.2] | 76.7% | 100% | 2673.3 ms | 5561.0 ms | 618.5 ms | 1913.8 ms | 1112.9 MB | 15 | `{'qwen2.5:0.5b': 11, 'qwen2.5:1.5b': 19}` |

## Specialized Workloads
```json
{
  "cold_vs_warm": {
    "cold_start_total_ms": 4748.548200004734,
    "warm_repeat_mean_ms": 648.5467333501825
  },
  "cache_hit_vs_miss": {
    "uncached_routing_ms": 499.8462999938056,
    "cached_routing_ms": 1.8338001100346446
  },
  "concurrent_queue_delays_ms": [
    0.07,
    818.34,
    491.16
  ],
  "concurrent_statuses": [
    "completed",
    "completed",
    "completed"
  ]
}
```
