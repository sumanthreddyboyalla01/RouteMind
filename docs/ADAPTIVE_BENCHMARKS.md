# RouteMind Phase 5 Adaptive Benchmarks & Ablation Study

## 1. Leakage-Free Corpus (`adaptive_v5.0.0`)

`benchmarks/verification_workloads.py` built `datasets/benchmarks/adaptive_v5_corpus.jsonl` (**120** unique queries across 9 task categories, grouped split into `43` dev / `77` frozen eval):
- Verified **0 exact or near-duplicate overlaps (`>= 0.85` 6-gram Jaccard)** against ALL Phase 1–4 datasets (`dev_v1.jsonl`, `routemind_v2.0.0` `train`/`validation`/`test`, and `live_eval_v4.jsonl`).
- Benchmark ground truth (`reference_answer`) is **never** passed to `InferenceOrchestrator` or `VerificationEngine` during live inference.

---

## 2. Stage 1 Smoke Results (`results/adaptive_smoke_v5`, N = 9 Items × 4 Policies)

| Policy | Init Acc | Final E2E | Pure-LLM E2E | Recovered/Dmg | Mean Lat | Mean Priv RAM | Switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_0.5b` | 71.4% | 71.4% `[35.9, 91.8]` | 71.4% | `+0/-0` | 1191.3 ms | 728.4 MB | 0 |
| `always_1.5b` | 71.4% | 71.4% `[35.9, 91.8]` | 71.4% | `+0/-0` | 2606.9 ms | 1362.1 MB | 0 |
| `small_first_fallback` | 37.5% | 71.4% `[35.9, 91.8]` | 71.4% | `+2/-0` | 2154.2 ms | 738.0 MB | 0 |
| `adaptive` | 25.0%* | 71.4% `[35.9, 91.8]` | 71.4% | `+3/-0` | 10514.8 ms | 864.4 MB | 2 |

*\*Smoke pre-fix note*: `adaptive_smoke_v5` ran prior to aligning `init_eval_status` `"unevaluated"` denominators for deferred `v5_code` items (`8` vs `7`); fixed cleanly before Stage 4 frozen evaluation below (`evaluable_count = 28` matched on both initial and final).

---

## 3. Stage 4 Frozen Independent Evaluation (`results/adaptive_eval_v5`)

**Configuration**: `36` stratified frozen `adaptive_v5_eval.jsonl` queries (`28` objectively evaluable + `8` `basic_coding`/`unsupported_open_ended`), `7` policies (`252` live local executions), `num_ctx=1024`, `temperature=0.0`, warmed MiniLM embedding cache before timing, randomized policy order:
`['small_first_fallback', 'always_1.5b', 'switching_aware', 'neural_residency_fallback', 'always_0.5b', 'adaptive', 'small_first_verified']`.

| Policy | Init Acc | Final E2E (95% CI) | Pure-LLM E2E | Rec/Dmg | Verif Prec / Rec | Mean Lat | P95 Lat | Mean Verif | Mean Priv RAM | Switches | Sources |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `always_0.5b` | 67.9% | 67.9% `[49.3, 82.1]` | 67.9% | `+0/-0` | N/A | **700.4 ms** | 1923.5 ms | N/A | **744.8 MB** | 0 | `initial: 36` |
| `small_first_verified` | 67.9% | 67.9% `[49.3, 82.1]` | 67.9% | `+0/-0` | 100% / 44.4% (`tp=4,tn=5,fn=5`) | 738.9 ms | 2157.7 ms | 0.74 ms | 747.1 MB | 0 | `initial: 36` |
| `always_1.5b` | 75.0% | 75.0% `[56.6, 87.3]` | 75.0% | `+0/-0` | N/A | 1238.3 ms | 3630.1 ms | N/A | 1395.0 MB | 0 | `initial: 36` |
| `switching_aware` | 71.4% | 71.4% `[52.9, 84.7]` | 71.4% | `+0/-0` | N/A | 1413.9 ms | 4080.7 ms | N/A | 1323.5 MB | 1 | `initial: 36` |
| `small_first_fallback` | 50.0% | 71.4% `[52.9, 84.7]` | **71.4%** | **`+6/-0`** | **100% / 100%** (`tp=4,tn=10,fp=0,fn=0`) | 1280.6 ms | 3404.4 ms | 1.28 ms | **763.1 MB** | **0** | `initial: 30, retry: 6` |
| `adaptive` | 50.0% | 75.0% `[56.6, 87.3]` | **75.0%** | **`+7/-0`** | **100% / 100%** (`tp=3,tn=9,fp=0,fn=0`) | 2681.4 ms | 6816.6 ms | 1.24 ms | 1234.8 MB | 5 | `initial: 29, retry: 3, fallback: 4` |
| `neural_residency_fallback` | 57.1% | **78.6%** `[60.5, 89.8]` | **78.6%** | **`+6/-0`** | **100% / 100%** (`tp=5,tn=7,fp=0,fn=0`) | 2671.5 ms | 7817.8 ms | 1.25 ms | 1290.4 MB | 4 | `initial: 32, fallback: 3, retry: 1` |

### Paired McNemar Tests vs `always_1.5b` (N = 28 Evaluable)
- `neural_residency_fallback`: `+2` / `-1` (`+3.6%`, `p = 1.0`, **not statistically significant** at `N=28`)
- `adaptive`: `+2` / `-2` (`0.0%`, `p = 1.0`)
- `small_first_fallback`: `+6` / `-7` (`-3.6%`, `p = 1.0`)
- `always_0.5b`, `small_first_verified`: `+6` / `-8` (`-7.1%`, `p = 0.791`)
- `switching_aware`: `+0` / `-1` (`-3.6%`, `p = 1.0`)

---

## 4. Honest Scientific & Infrastructure Findings

1. **Same-Model Recovery (`small_first_fallback`) Delivered Real Efficiency Value**: Recovering `+6` initially invalid `0.5b` outputs (zero damaged answers, `100%` verifier precision) raised `0.5b` accuracy from `50.0%` initial to `71.4%` **pure-LLM** accuracy while keeping **0 model switches**, **`763.1 MB` mean private RAM (`632 MB` below `always_1.5b`)**, and **`1280.6 ms` mean latency** (matching `always_1.5b` latency within `42 ms`).
2. **Cross-Model Escalation Paid Heavy Switch Tax**: Although `neural_residency_fallback` reached the highest point estimate (`78.6%`), `4` cold cross-model switches doubled mean latency (`2671.5 ms` vs `1238.3 ms` `always_1.5b`), and the `+3.6%` difference over `always_1.5b` is not statistically significant (`p=1.0`, `N=28`).
3. **Why Verification-Only Had Lower Recall on Unverifiable Tasks**: On `small_first_verified`, 5 of 9 incorrect initial outputs occurred on classification/logical tasks whose format was valid (`UNCERTAIN`) rather than syntactically `INVALID` (`recall = 44.4%`, `false_acceptance = 0.0%`). Bounded verification cannot catch fluent errors on tasks lacking deterministic ground truth.
4. **Online Operational Telemetry (`305` Completed Runs)**: `qwen2.5:0.5b` averaged `659.5 ms` (`748.5 MB` private RAM, `2530.7 ms` load) vs `qwen2.5:1.5b` `1382.1 ms` (`1387.4 MB` private RAM, `3642.9 ms` load), with `100%` operational completion (`0` crashes).

---

## 5. Reproduction Command
```powershell
.\.venv\Scripts\python.exe -m benchmarks.adaptive_runner --stage frozen_eval --limit 36 --seed 5505 --no-resume
```
