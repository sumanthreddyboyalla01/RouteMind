# RouteMind Phase 7 Frozen Experimental Protocol (`protocol_v7.0.0`)

**Status**: Frozen prior to Phase 7 final evaluation runs  
**Dataset**: `routemind_final_v7` (100 dev queries + 200 independent final evaluation queries; 0 overlap with Phases 1–6)  
**Hardware Host**: Windows 11 · Intel Core i7-13620H (10 physical / 16 logical cores) · ~15.70 GB RAM · CPU-only · Ollama `0.40.21`  
**Permitted Candidate Models**: `qwen2.5:0.5b` (`Q4_K_M`) and `qwen2.5:1.5b` (`Q4_K_M`) (`qwen3.5:4b` excluded by policy)  
**Frozen Neural Artifacts**: `models/router/v1/` (preserved untouched)

---

## 1. Pre-Registered Hypotheses

- **H1 (Residency & Switch Reduction)**: Residency-aware policies reduce unnecessary model-switching overhead compared with naive per-query switching (`balanced` / `latency_first`) while avoiding static `1.5B` collapse under tuned hysteresis/margins.
- **H2 (Bounded Same-Model Recovery)**: `small_first_fallback` (same-model verification + retry without cross-model escalation) improves end-to-end correctness over unverified `always_0.5b` on independently verifiable tasks while preserving low RAM overhead.
- **H3 (Small-First Efficiency vs 1.5B)**: `small_first_fallback` provides a practically useful quality-memory trade-off against `always_1.5b`, evaluated against a pre-registered practical non-inferiority accuracy margin of **Δ ≥ −5.0 percentage points** (defined prior to seeing Phase 7 final outcomes).
- **H4 (Exact Cache Speedup)**: Exact verified response caching substantially reduces tail/mean user latency across mixed workloads with `0%`, `25%`, `50%`, and `75%` exact repeat rates under matched cold/warm residency.
- **H5 (Verification Reliability Boundaries)**: Deterministic verification catches objective format, extraction, JSON schema, and arithmetic errors without claiming general factual verification (`UNCERTAIN`/`UNSUPPORTED` preserved).
- **H6 (Neural Router Value)**: Evaluates whether the trained `31,683`-parameter multi-task router adds predictive/operational value over simpler deterministic heuristics (`query_length_heuristic`, `resource_aware_heuristic`, `resident_first`) or whether simpler hybrid rules perform equally well.

*(Hypotheses do not require positive confirmation; negative or null findings will be reported verbatim.)*

---

## 2. Evaluation Populations, Primary Metrics & Statistics

- **Evaluable Subpopulation**: Objectively verifiable categories (`arithmetic`, `logical_reasoning`, `nli`, `information_extraction`, `structured_json_generation`, `text_classification`, `reading_comprehension`, `constraint_satisfaction`, `multi_step_reasoning`) with ground-truth references (`n_eval_obj`) kept strictly separate from `code_understanding` (syntax check only) and `unsupported_open_ended` (`UNCERTAIN`/`UNSUPPORTED` behavior verification).
- **Primary Metrics**:
  1. Pure-LLM end-to-end accuracy (`pure_llm_e2e_accuracy`) vs total solver-inclusive accuracy (`final_e2e_accuracy`)
  2. End-to-end user-perceived latency (`mean`, `median`, `P95` ms, including feature extraction, queue delay, switch/load, generation, verification, recovery)
  3. Process-tree private RAM (`mean` and `peak` MB) & model switch counts
- **Statistical Methods**:
  - Wilson score 95% confidence intervals for binary proportions
  - Paired exact McNemar test vs `always_1.5b` and `always_0.5b` on matched queries (Holm-Bonferroni adjusted across multi-policy confirmatory comparisons)
  - Paired bootstrap 95% CIs (2,000 resamples, seed `7007`) for mean latency and private memory deltas
  - Equivalence / non-inferiority interval check (`Δ ≥ −5.0 pp`) for H3

---

## 3. Shared Generation, Residency, ResourceGuard & Stopping Configuration

- **Shared Settings Across All Strategies**: `num_ctx=1024`, `temperature=0.0`, `max_output_tokens=128`, `timeout_seconds=45.0`, `verification_mode="verified"`, `exact_response_cache=False` (for unique-query runs), `semantic_cache=False`, `max_attempts=2`, `max_model_transitions=1`.
- **Counterbalanced Resumable Execution**: Strategies run across balanced query blocks with explicit residency reset/control where configured so earlier policies do not artificially pre-warm subsequent policies' caches without documentation.
- **Seeds**: Corpus construction seed `7070`; Stage 1/2 Dev seed `7100`; Stage 4 Final Eval seed `7200`; Cache/Serving seed `7300`.
- **ResourceGuard & Stopping Rules**: Non-overridable (`min_available_ram_mb=2048`, `min_available_ram_loaded_mb=1024`, `max_ram_percent=90%`, `critical_ram_percent=95%`). Explicit `max_requests` & `max_runtime_seconds` per resumable batch. Benchmark aborts safely on sustained critical pressure.

---

## 4. Staged Execution Plan

1. **Stage 1 & 2 (Dev Split, n=100)**: Tune switching margin & adaptive residency parameters (`switching_aware_v2` / `hybrid_margin_fallback`) purely on dev queries + check verification & cache thresholds.
2. **Stage 3 (Freeze)**: Freeze policy weights/thresholds (`policy_v7.0.0`), verifier rules (`routemind_verif_v2`), and `routemind_final_v7_eval.jsonl` SHA-256 checksums before running final evaluation.
3. **Stage 4 (Independent Final Evaluation, n=200 stratified / resumable)**: Evaluate static baselines (`always_0.5b`, `always_1.5b`), heuristics (`query_length_heuristic`, `resource_aware_heuristic`, `resident_first`), `small_first_fallback`, tuned residency neural policy (`switching_aware_v2`), and `neural_residency_fallback` (plus offline oracle upper bound over paired 0.5B/1.5B observations).
4. **Stage 5 (Isolated Sub-Studies)**:
   - Cache mix benchmark (`0%`, `25%`, `50%`, `75%` exact repeat rates + repeated runs)
   - Expanded 110+ case Semantic Cache Adversarial Validation (`dev` thresholds + independent `eval` validation set)
   - Embedding & Router Latency/Memory Ablation (`MiniLM` vs `TfidfSvd` vs lexical heuristics)
   - Controlled Live HTTP Serving & Concurrency Bursts (`2`, `4` concurrent requests, cancellation, 60-request sustained sequence)
