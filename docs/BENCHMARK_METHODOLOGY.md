# RouteMind Phase 2 Benchmark & Labeling Methodology

## 1. Controlled Cross-Model Comparison Rules

- **Identical Query Content & Settings**: Every candidate model receives the exact same prompt text, `num_ctx` (`1024` or `2048`), `temperature` (`0.0`), `seed` (`42`), and per-item `maximum_output_tokens`.
- **Sequential Model Execution**: Models are benchmarked sequentially and explicitly unloaded between models/modes to prevent concurrent RAM contention on 16 GB CPU-only hardware.
- **Cold-Start vs. Warm-Start Separation**: Warm runs preload once and retain `keep_alive="5m"`; cold runs unload via `keep_alive=0` before each request. Both record `/api/ps` pre-check and `load_duration_ms`.
- **Optional Seeded Randomization**: `--randomize-order` shuffles model and item order deterministically using `--seed`.
- **Strict Status Separation**: Timeouts (`InferenceTimeoutError`), cancelled/interrupted runs (`InferenceCancelledError`), failed requests, and `unevaluated` items are never conflated with `incorrect` answers or successful completions.

## 2. Staged Benchmarking Workflow

1. **Stage 1 — Smoke Benchmark (6 prompts)** across `qwen2.5:0.5b` and `qwen2.5:1.5b`:
   ```powershell
   .\.venv\Scripts\python.exe -m benchmarks.run --models qwen2.5:0.5b qwen2.5:1.5b --dataset datasets\processed\train.jsonl --limit 6 --num-ctx 1024 --temperature 0.0 --seed 42 --mode warm --stream
   ```
2. **Stage 2 — Pilot Benchmark (24–30 stratified prompts)**:
   ```powershell
   .\.venv\Scripts\python.exe -m benchmarks.run --models qwen2.5:0.5b qwen2.5:1.5b --dataset datasets\processed\train.jsonl --limit 30 --num-ctx 1024 --temperature 0.0 --seed 42 --mode warm --stream
   ```
3. **Stage 3 — Resumable Training Data Collection (e.g., 300 queries in bounded batches)**:
   ```powershell
   # Initial bounded batch (e.g., 50 requests or 600s budget)
   .\.venv\Scripts\python.exe -m benchmarks.run --models qwen2.5:0.5b qwen2.5:1.5b --dataset datasets\processed\train.jsonl --limit 300 --num-ctx 1024 --temperature 0.0 --seed 42 --mode warm --stream --max-requests 50

   # Resume safely from checkpoint without duplicate records
   .\.venv\Scripts\python.exe -m benchmarks.run --resume <experiment_id> --max-requests 50
   ```
   *(Incompatible resume parameters such as changed `--models`, `--num-ctx`, `--temperature`, or `--seed` are rejected rather than silently merged.)*

## 3. Model Performance Labels & Routing Targets

`scripts/export_labels_and_analytics.py` transforms raw `records.jsonl` files into:
- `datasets/processed/model_performance.jsonl`: 21-field per-`(sample, model, repetition)` records preserving `null` for missing metrics.
- `datasets/processed/routing_targets.jsonl`: Per-query multi-objective targets (`pareto_frontier_candidates`, `fastest_correct_model`, `lowest_resource_correct_model`, `quality_first_candidate`, `latency_first_candidate`), explicitly abstaining (`abstain_none_correct` or `abstain_insufficient_evidence`) whenever no candidate succeeded or comparable coverage is incomplete.
- `results/analytics_*/analytics_report.md` + `plots/*.svg`: Wilson 95% confidence intervals, disagreement matrices, and an **offline oracle upper bound** (explicitly documented as an upper bound over known outcomes, not an implemented intelligent router).
