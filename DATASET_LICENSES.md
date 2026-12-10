# RouteMind Dataset Licenses & Redistribution Policy

RouteMind separates **synthetic deterministic benchmarks**, **sanitized aggregate evaluation bundles**, and **third-party public dataset subsets** so every artifact preserves upstream attribution and share-alike terms.

---

## 1. Repository-Included Datasets (`MIT`)

The following corpora contain 100% deterministically generated synthetic prompts/references authored for RouteMind or sanitized aggregate summaries with zero raw copyrighted passages:

| Artifact Path | Version | Items | License |
|---|---|---|---|
| `datasets/benchmarks/dev_v1.jsonl` | `dev_v1.0.0` | `60` | **MIT** |
| `datasets/benchmarks/live_eval_v4.jsonl` | `live_eval_v4` | `30` | **MIT** |
| `datasets/benchmarks/adaptive_v5_*.jsonl` | `adaptive_v5.0.0` | `120` | **MIT** |
| `datasets/benchmarks/routemind_final_v7_*.jsonl` | `routemind_final_v7` | `300` | **MIT** |
| `datasets/benchmarks/recorded_experiments/` | `Phase 1–7 Snapshots` | Sanitized summaries & plots | **MIT** |
| `datasets/benchmarks/public_benchmark_bundle.json` | `v1.0.0-rc.1` | Aggregate summaries | **MIT** |

---

## 2. Derived `routemind_v2.0.0` Corpus (`CC-BY-SA-4.0` Share-Alike Notice)

`datasets/processed/` (`corpus.jsonl`, `train.jsonl`, `validation.jsonl`, `test.jsonl`, `model_performance.jsonl`, `routing_targets.jsonl`) combines `synthetic_deterministic_generator` (`gen_v2.0.0`, MIT) with public extracts from:

| Upstream Source | Upstream Split / Revision SHA | Rows Fetched | Upstream License | Upstream URL |
|---|---|---:|---|---|
| `openai/gsm8k` | `test@740312add8` | `130` | **MIT** | https://huggingface.co/datasets/openai/gsm8k |
| `tau/commonsense_qa` | `validation@94630fe30d` | `70` | **MIT** | https://huggingface.co/datasets/tau/commonsense_qa |
| `rajpurkar/squad` | `validation@7b6d24c440` | `800` | **CC-BY-SA-4.0** | https://huggingface.co/datasets/rajpurkar/squad |
| `stanfordnlp/snli` | `validation@cdb5c3d5ee` | `160` | **CC-BY-SA-4.0** | https://huggingface.co/datasets/stanfordnlp/snli |

- **Raw Cache Redistribution Excluded**: Raw downloaded extracts (`datasets/raw/*.jsonl`) are excluded from Git via `.gitignore`; only provenance metadata (`datasets/raw/*.meta.json`) and construction scripts (`training/`) are checked into Git so anyone can re-fetch from upstream Hugging Face URLs identically.
- **Share-Alike Obligation on `datasets/processed/`**: Any redistribution or adaptation of `datasets/processed/*.jsonl` files containing extracts from `rajpurkar/squad` or `stanfordnlp/snli` must preserve attribution and remain licensed under **CC-BY-SA-4.0** (not MIT). Original RouteMind synthetic rows and telemetry schema metadata remain dual-compatible under MIT / CC-BY-SA-4.0.
