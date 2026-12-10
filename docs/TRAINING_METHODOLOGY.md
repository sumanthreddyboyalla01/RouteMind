# RouteMind Phase 3 Training Methodology

## 1. Target Definitions & Missing Telemetry Policy

All training and evaluation records are derived strictly from comparable local Ollama executions under unified configuration (`mode="warm"`, `num_ctx=1024`, `temperature=0.0`, verified model digests).

- **Quality Target (`y_end_to_end_success`)**: Binary end-to-end correctness (`1.0` if request completed and passed automated evaluation; `0.0` if incorrect or if request timed out/failed; masked only when completed `code_test_cases` is `unevaluated` without Docker sandbox).
- **Latency Target (`y_log_latency`)**: $\ln(1 + \text{end\_to\_end\_latency\_ms})$ on `completed` requests only (`latency_mask=False` when timed out, failed, or interrupted so censored latency is never coerced to `0`).
- **Memory Target (`y_memory_mb`)**: `sampled_peak_process_tree_private_mb` (sum of non-overlapping private working-set MB across Ollama server/runner PIDs; `memory_mask=False` if unavailable).

## 2. Masked Multi-Task Loss Objective (`training/losses.py`)

Given mini-batch mask indicators $m_i^{(q)}, m_i^{(l)}, m_i^{(m)} \in \{0, 1\}$, the loss is:

$$\mathcal{L} = w_q \, \frac{\sum_i m_i^{(q)} \, \text{BCEWithLogits}(\hat{z}_i, y_i^{(q)})}{\max(1, \sum_i m_i^{(q)})} + w_l \, \frac{\sum_i m_i^{(l)} \, \text{Huber}_\beta(\hat{y}_i^{(l)}, \ln(1 + t_i))}{\max(1, \sum_i m_i^{(l)})} + w_m \, \frac{\sum_i m_i^{(m)} \, \text{Huber}_\beta(\hat{m}_i / S_m, \, m_i / S_m)}{\max(1, \sum_i m_i^{(m)})}$$

where $S_m = 500.0\text{ MB}$ rescales memory magnitudes to match quality BCE and log-latency Huber gradients ($\beta = 0.5$, default weights $w_q = 1.0, w_l = 0.5, w_m = 0.5$).

## 3. Leakage Prevention Protocol

1. **Grouped Splits**: Inherited directly from `routemind_v2.0.0` (`717 train / 150 validation / 150 test`) with zero template-family, near-duplicate-group, or `dev_v1.jsonl` overlap.
2. **Paired Query Alignment**: Both candidate models (`qwen2.5:0.5b` and `qwen2.5:1.5b`) for a given `sample_id` reside strictly in the same split (`assemble_split_dataset` raises `ValueError` on any cross-split mismatch).
3. **Train-Only Fitting**: `FeaturePreprocessor` standardization means/stds, `TfidfSvdEmbeddingProvider`, and `CandidateModelMetadata` empirical priors are fit exclusively on `train` rows.
4. **Validation-Only Selection & Calibration**: Bounded hyperparameter comparison, `TemperatureScaler`, and policy weight choices occur exclusively on `validation`.
5. **Frozen Test Lock**: Before evaluating on `datasets/processed/test.jsonl`, `training/train.py` writes `frozen_eval_config.json` containing SHA-256 weight/metadata checksums; `--phase eval_test` verifies checksum match and refuses to execute if any artifact changed.

## 4. Confidence Calibration (`backend/routing/calibration.py`)

Uncalibrated quality logits $\hat{z}$ from validation predictions are scaled via single-parameter temperature scaling $\hat{p}_{\text{cal}} = \sigma(\hat{z} / T)$ minimizing validation negative log-likelihood over $T \in [0.2, 5.0]$. Quality calibration is evaluated via Brier score, log loss, Expected Calibration Error (10 equal-width bins), and reliability diagrams before and after scaling.

## 5. Multi-Objective Policy (`backend/routing/policy.py`)

For each hardware-feasible candidate whose calibrated probability exceeds `min_confidence_threshold`, utility is computed using training-derived normalization bounds:

$$U(q, h, m) = w_Q \, \hat{p}_{\text{cal}} - w_L \, \hat{u}_{\text{lat}} - w_M \, \hat{u}_{\text{mem}}$$

Supported modes (`balanced`, `quality_first`, `latency_first`, `memory_first`) share deterministic tie-breaking on `(utility desc, p_cal desc, latency asc, memory asc, model_id asc)`, alongside explicit abstention modes (`no_feasible_model`, `low_confidence`).
