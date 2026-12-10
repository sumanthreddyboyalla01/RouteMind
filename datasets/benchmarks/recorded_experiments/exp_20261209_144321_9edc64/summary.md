# RouteMind Benchmark Report — `exp_20261209_144321_9edc64`

## Experiment Metadata
- **Timestamp (UTC)**: 2026-12-09T14:43:21.263874+00:00
- **Dataset**: `datasets\benchmarks\dev_v1.jsonl` (version: `dev_v1.0.0`, items selected: 3)
- **Models**: `qwen3.5:4b`
- **Execution Mode**: `warm` | **Repetitions**: 1 | **Seed**: 42
- **Generation Params**: `num_ctx=2048`, `max_tokens=per-item`, `temperature=0.0`, `stream=True`, `timeout=240.0s`
- **Runtime**: `ollama` (version: `0.40.21`)

## Hardware Environment
- **OS**: Windows-11-10.0.26300-SP0
- **CPU**: 13th Gen Intel(R) Core(TM) i7-13620H (10 cores / 16 logical)
- **System RAM**: 16076.87 MB
- **GPU / Acceleration**: CPU-only monitoring (nvidia-smi executable not found in PATH)

## Model Summary

| Model | Mode | Completed / Total | End-to-End Success | Completed Accuracy | Unevaluated | Mean Latency | Median Latency | P95 Latency | Mean Tok/s | Sampled Peak RAM | Sampled Peak Ollama RSS | Sampled Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3.5:4b` | `warm` | 3/3 | 100.0% | 50.0% | 1 | 34185.83 ms | 30436.06 ms | 45338.54 ms | 0.86 tok/s | 15811.93 MB | 81.52 MB | N/A |

### Breakdown: `qwen3.5:4b` (`warm`)

#### By Task Category
| Category | Completed / Total | Completed Accuracy | Unevaluated | Mean Latency |
| --- | ---: | ---: | ---: | ---: |
| `arithmetic` | 1/1 | 0.0% | 0 | 30436.06 ms |
| `basic_coding` | 1/1 | N/A | 1 | 46994.37 ms |
| `information_extraction` | 1/1 | 100.0% | 0 | 25127.05 ms |

#### By Difficulty
| Difficulty | Completed / Total | Completed Accuracy | Unevaluated | Mean Latency |
| --- | ---: | ---: | ---: | ---: |
| `easy` | 1/1 | N/A | 1 | 46994.37 ms |
| `hard` | 2/2 | 50.0% | 0 | 27781.56 ms |

## Measurement Notes
- `Completed Accuracy` is computed strictly over completed responses whose evaluation method ran (`correct / evaluated_completed_count`), excluding unevaluated items such as deferred code execution.
- `End-to-End Success` measures request completion reliability (`completed_requests / total_requests`).
- Memory figures reflect periodic background sampling (`sampled_peak`), not exact hardware peak counters. Energy consumption is not measured.
