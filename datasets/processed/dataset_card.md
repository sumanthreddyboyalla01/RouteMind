# RouteMind Phase 2 Dataset Card (`routemind_v2.0.0`)

## 1. Overview & Intended Use
- **Purpose**: Empirical corpus for benchmarking local open-weight LLMs and collecting observed quality, latency, and hardware-cost labels to train a future hardware-aware router (Phase 3+).
- **Scope**: 10 objectively evaluable task categories combining verified ungated public datasets and deterministic, independently computed synthetic generators.
- **Leakage Separation**: Strictly disjoint from the Phase 1 60-question development/regression benchmark (`datasets/benchmarks/dev_v1.jsonl`).
- **Feature Hygiene**: Reference answers, evaluation outcomes, dataset source shortcuts, and post-hoc difficulty labels must NOT be leaked as inference-time router features unless explicitly computable from the raw prompt.

## 2. Sources & Licensing
| Source | Split & Revision | License | Raw Rows Cached |
| --- | --- | --- | ---: |
| `openai/gsm8k` | `test@740312add8` | `MIT` | 130 |
| `stanfordnlp/snli` | `validation@cdb5c3d5ee` | `CC-BY-SA-4.0` | 160 |
| `rajpurkar/squad` | `validation@7b6d24c440` | `CC-BY-SA-4.0` | 800 |
| `tau/commonsense_qa` | `validation@94630fe30d` | `MIT` | 70 |
| `synthetic_deterministic_generator` | `gen_v2.0.0` | `MIT-RouteMind-Generated` | 657 (unique) |

## 3. Quality, Deduplication & Leakage Validation
- **Raw candidate samples**: 1040
- **Unique samples after dedup**: 1017
- **Exact duplicates removed**: 23
- **Normalized duplicates removed**: 0
- **Near-duplicate groups detected**: 56 (165 pairs)
- **Overlaps with `dev_v1.jsonl` pinned out of test**: 15
- **Cross-split leakage check passed**: `True` (leaked templates=0, leaked dup groups=0, dev_v1-in-test overlaps=0)

## 4. Split Distribution (Grouped Splitting)
| Split | Count | Share |
| --- | ---: | ---: |
| `train` | 717 | 70.5% |
| `validation` | 150 | 14.7% |
| `test` | 150 | 14.7% |

### Category Distribution Across Splits
| Task Category | Total | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| `arithmetic_reasoning` | 105 | 69 | 18 | 18 |
| `code_understanding` | 102 | 76 | 13 | 13 |
| `constraint_satisfaction` | 101 | 68 | 17 | 16 |
| `information_extraction` | 105 | 79 | 13 | 13 |
| `logical_reasoning` | 104 | 70 | 17 | 17 |
| `multi_step_problem_solving` | 97 | 65 | 16 | 16 |
| `natural_language_inference` | 100 | 70 | 15 | 15 |
| `reading_comprehension` | 100 | 69 | 15 | 16 |
| `structured_json_generation` | 98 | 72 | 13 | 13 |
| `text_classification` | 105 | 79 | 13 | 13 |

## 5. Prompt Length Distribution (Characters)
- Min: 53 | Median: 203.0 | Mean: 258.6 | P95: 740.0 | Max: 1134

## 6. Known Limitations & Biases
- `synthetic_deterministic_generator` items cover structured templates with randomized values; grouped splitting keeps entire template families in a single split so test accuracy measures cross-template generalization rather than template memorization.
- `rajpurkar/squad` items were filtered to short contexts (`<= 950` chars) and concise answers (`<= 45` chars) so they fit safely inside conservative `num_ctx=1024..2048` budgets on CPU-only hardware.
- Difficulty annotations are deterministic rule-based heuristics (`difficulty_annotation_method`) rather than calibrated IRT difficulty scores.
- Unbenchmarked corpus samples remain distinct from model-performance labels (`model_performance.jsonl`).
