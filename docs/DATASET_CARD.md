# RouteMind Dataset Card

## 1. Benchmark Corpus Inventory

| Corpus | Version | Total Unique Queries | Splits | Objective Categories | Open-Ended Safety Probe | License & Source |
|---|---|---:|---|---|---|---|
| Development Corpus | `dev_v1.0.0` | `60` | Dev regression only | 6 (`10` each) | — | MIT (Synthetic deterministic) |
| Router Training Corpus | `routemind_v2.0.0` | `1,017` | `717` train / `150` val / `150` test (`2,034` paired obs) | 10 categories | — | Public datasets / MIT synthetic |
| Live Smoke/Pilot Corpus | `live_eval_v4` | `30` | Evaluation only | Mixed verifiable | — | MIT (Synthetic deterministic) |
| Adaptive Suite | `adaptive_v5.0.0` | `120` | `43` dev / `77` eval (`36` core eval) | 8 verifiable categories | `12` (`unsupported_open_ended`) | MIT (Synthetic deterministic) |
| **Phase 7 Final Corpus** | **`routemind_final_v7`** | **`300`** | **`102` dev / `198` eval** (`99` stratified final tested = `693` runs) | **10 verifiable (`93` dev / `180` eval)** | **`27` (`9` dev / `18` eval)** | **MIT (Synthetic deterministic v7)** |

---

## 2. Phase 7 `routemind_final_v7` Composition & Integrity

Generated deterministically by [benchmarks/final_workloads.py](file:///d:/Project2/benchmarks/final_workloads.py) (`seed=7070`) and frozen cleanly in `datasets/benchmarks/routemind_final_v7_manifest.json`:

- **SHA-256 Checksums**:
  - `routemind_final_v7_corpus.jsonl`: `8d7cd6fe3ed366c501f609a016cb0d74e74973c00f6b09118167d28ae944ddbf`
  - `routemind_final_v7_dev.jsonl`: `e7b9205ec2b03d69ea04f96fbb08ca3475bd8dbdf74f602631b1d39271aa95f3`
  - `routemind_final_v7_eval.jsonl`: `306f43c77e4bebcec33e459952f8997799e5cc6efe4ee15036538969ffc59938`
- **Leakage & Duplicate Prevention**:
  - `internal_duplicates_removed`: **`0`**
  - `overlap_with_phase1_to_6` (normalized exact + 6-gram Jaccard `>= 0.88` against `dev_v1`, `train`, `validation`, `test`, `live_eval_v4`, and `adaptive_v5_corpus`): **`0`**
  - `near_dup_dev_eval`: **`0`**
  - Distinct template families (`*_dev` vs `*_eval`) enforced across all 11 categories (`arithmetic`, `logical_reasoning`, `nli`, `information_extraction`, `structured_json_generation`, `text_classification`, `reading_comprehension`, `constraint_satisfaction`, `multi_step_reasoning`, `code_understanding`, `unsupported_open_ended`).

## 3. Limitations & Ethical Use

- `routemind_final_v7` tasks represent structured reasoning, classification, JSON formatting, and static Python trace checks (`max_tokens=24..96`), **not** broad open-world chat benchmarks.
- `unsupported_open_ended` items have `evaluable_for_accuracy=false` and are excluded from accuracy denominators; they verify that `VerificationEngine` refrains from claiming factual truth.
- `semantic_cache` adversarial pairs ([phase7_validation.py](file:///d:/Project2/backend/caching/phase7_validation.py)) contain `40` dev + `80` held-out pairs spanning `16` distinct failure modes (`numeric`, `entity`, `negation`, `unit`, `currency`, `date`, `temporal`, `source_context`, `instruction`, `ambiguous_intent`, `conversation_context`, `namespace_isolation`, `model_digest`, `verifier_version`, `ttl_expiration`, `sensitive_content`).
