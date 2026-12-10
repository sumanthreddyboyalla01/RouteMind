# RouteMind Neural Router Architecture

## 1. Design Objective

RouteMind formulates local model routing as a **candidate-conditioned multi-task prediction problem** followed by an independent **hardware-constrained multi-objective selection policy**.

Given an incoming query $q$, pre-inference hardware state $h$, and candidate open-weight model $m \in \mathcal{M}$, the router constructs an input feature vector $x(q, h, m) \in \mathbb{R}^{D}$ strictly from pre-inference observables and predicts:

1. $\hat{z}_q(q, h, m)$ — uncalibrated log-odds of **end-to-end task correctness** (converted to calibrated probability via validation-fitted temperature scaling: $\hat{p}_{\text{cal}} = \sigma(\hat{z}_q / T)$).
2. $\hat{y}_{\text{lat}}(q, h, m)$ — expected **log-latency** $\ln(1 + \text{latency\_ms})$, yielding $\widehat{\text{latency\_ms}} = \exp(\hat{y}_{\text{lat}}) - 1$.
3. $\hat{y}_{\text{mem}}(q, h, m)$ — expected **process-tree private memory demand** (MB), capturing non-overlapping private working-set footprint across the Ollama server/runner hierarchy.

```mermaid
flowchart LR
    Q["Query Prompt"] --> L["Lexical Extractor (19 features)"]
    Q --> E["Local Embedder (MiniLM-L6-v2 384d / TF-IDF+SVD 64d + SQLite Hash Cache)"]
    H["Pre-Inference Hardware Snapshot"] --> HF["Hardware Features (10 features)"]
    M["Candidate Catalog + Train Priors"] --> CF["Candidate Features (11 features)"]
    L & E & HF & CF --> P["Training-Only StandardScaler"]
    P --> T["Shared Trunk: Linear(D->P) + LayerNorm + GELU + Dropout -> FC1 -> FC2"]
    T --> HQ["Quality Head (Logit -> Temp Scale)"]
    T --> HL["Log-Latency Head"]
    T --> HM["Private Memory Head (MB)"]
    HQ & HL & HM --> POL["RoutingPolicy (Balanced / Quality / Latency / Memory)"]
    H --> RG["Deterministic ResourceGuard (Never Overridden)"]
    RG --> POL
    POL --> DEC["Selected Candidate or Abstention"]
```

## 2. Strictly Pre-Inference Feature Groups (`backend/features/schema.py`)

`validate_no_leakage_features` programmatically rejects any label, post-inference telemetry, or source shortcut (`reference_answer`, `correctness_score`, `inference_latency_ms`, `eval_count`, `fastest_correct_model`, `source`, `task_category`, `difficulty_annotation`, `sample_id`).

1. **Lexical & Structural Query Features (19)**: `char_length`, `word_count`, `estimated_token_count`, `sentence_count`, `line_count`, `avg_word_length`, `lexical_diversity_ttr`, `digit_char_ratio`, `numeric_token_ratio`, `punctuation_density`, `uppercase_ratio`, `arithmetic_operator_density`, `code_like_token_density`, `json_pattern_score`, `question_mark_count`, `starts_with_wh_word`, `has_multiple_choice_options`, `has_strict_format_instruction`, `has_structured_context_marker`.
2. **Semantic Query Embeddings (`backend/embeddings/`)**:
   - Primary local dense provider: `sentence-transformers/all-MiniLM-L6-v2` (384-d L2-normalized CPU embeddings, unloaded after batch extraction to avoid competing for memory with resident LLMs).
   - Lightweight CPU baseline: training-fitted `TfidfVectorizer` + `TruncatedSVD` (64-d normalized projection).
   - Backed by `PersistentEmbeddingCache` (`data/embedding_cache.sqlite`) keyed by `SHA-256(model_id || model_version || text)`.
3. **Pre-Inference Hardware Context (10)**: `available_ram_mb`, `total_ram_mb`, `available_ram_ratio`, `cpu_utilization_percent`, `cpu_physical_cores`, `cpu_logical_cores`, `has_gpu_vram`, `available_gpu_vram_mb`, `configured_num_ctx`, `requested_max_output_tokens`.
4. **Candidate Representation & Train-Only Priors (11)**: `candidate_param_billions`, `candidate_log_params`, `candidate_file_size_mb`, `candidate_is_quantized_q4`, `candidate_is_resident`, `candidate_est_runtime_ram_mb`, `candidate_ram_headroom_mb`, `candidate_hist_accuracy`, `candidate_hist_completion_rate`, `candidate_hist_mean_latency_ms`, `candidate_hist_mean_private_mb`. Priors are computed strictly on `train` observations (`compute_candidate_training_priors`).

## 3. Portable Serving Inference (`backend/routing/predictor.py`)

During training (`training/model.py`), `MultiTaskRouterNet` uses PyTorch (`AdamW`, gradient clipping, early stopping). At export (`training/export.py`), weights are saved to both PyTorch `.pt` and compressed NumPy `router_weights.npz` (and ONNX when supported). At inference time, `RouterPredictor.predict(...)` executes `NumpyMultiTaskMLP.forward_batch(...)` without requiring PyTorch to load unless `SentenceTransformerEmbeddingProvider` is queried on an uncached prompt.

## 4. Safety Invariant

`RoutingPolicy` checks every candidate against `ResourceGuard.check_pre_inference(...)` and verifies `available_ram_mb >= max(file_size_mb, pred_memory_mb) + safety_margin_mb` for unloaded candidates. A neural network memory estimate can never override or weaken `ResourceGuard`.
