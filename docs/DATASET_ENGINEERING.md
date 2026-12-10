# RouteMind Phase 2 Dataset Engineering

## 1. Corpus Design & Target

Phase 2 constructs a **1,014-sample unique, objectively evaluable corpus** (`routemind_v2.0.0`, derived from 1,040 raw candidate queries) across 10 task categories, designed for future model-performance label collection and router training (Phase 3+).

- **Zero Paid Judges / Zero LLM-Generated Answers**: Every reference answer comes either from a verified public benchmark ground truth or an exact Python deterministic solver/evaluator.
- **No Hugging Face Auth Required**: Public subsets are retrieved from ungated Hugging Face Datasets Server endpoints and cached locally under `datasets/raw/` with revision SHA and license metadata.

## 2. Sources & Licensing Verification

| Source | Revision / Version | License | Raw / Unique Used | Task Categories |
| --- | --- | --- | ---: | --- |
| `openai/gsm8k` | `test@740312add8` | `MIT` | 110 / 110 | `arithmetic_reasoning` (60), `multi_step_problem_solving` (50) |
| `stanfordnlp/snli` | `validation@cdb5c3d5ee` | `CC-BY-SA-4.0` | 100 / 100 | `natural_language_inference` (100) |
| `rajpurkar/squad` | `validation@7b6d24c440` | `CC-BY-SA-4.0` | 100 / 97 | `reading_comprehension` (97, filtered to context <= 950 chars) |
| `tau/commonsense_qa` | `validation@94630fe30d` | `MIT` | 50 / 50 | `logical_reasoning` (50) |
| `synthetic_deterministic_generator` | `gen_v2.0.0` | `MIT-RouteMind-Generated` | 680 / 657 | 8 deterministic categories |

*(Note: `fancyzhx/ag_news` was inspected and intentionally excluded because its Hugging Face metadata lists `license: unknown`.)*

## 3. Canonical Schema (`DatasetSample`)

Every record in `datasets/processed/{corpus,train,validation,test}.jsonl` contains all 19 schema fields:
`sample_id`, `dataset_version`, `source`, `source_version`, `source_license`, `source_sample_id`, `task_category`, `task_subcategory`, `prompt`, `reference_answer`, `evaluation_method`, `difficulty_annotation`, `difficulty_annotation_method`, `prompt_length`, `maximum_output_tokens`, `template_family_id`, `duplicate_group_id`, `split`, `metadata`.

## 4. Deduplication & Leakage Prevention

1. **Exact & Normalized Deduplication**: Removes exact prompt duplicates (26 removed) and punctuation/whitespace/case-normalized duplicates.
2. **Near-Duplicate Clustering**: Uses discriminative 6-character shingles (`max_df=15` to ignore shared instruction boilerplate) with Jaccard similarity `>= 0.88` and Union-Find clustering to assign unified `duplicate_group_id`s (26 groups, 107 pairs).
3. **Grouped Train / Validation / Test Splitting**:
   - Connected components are formed over `(template_family_id, duplicate_group_id)` so synthetic templates, SNLI shared premises, SQuAD shared passages, and CommonsenseQA concepts NEVER span multiple splits.
   - Any group overlapping or near-duplicating the Phase 1 60-question `dev_v1.jsonl` benchmark (15 detected) is pinned away from `test`.
   - Resulting split sizes: **Train 718 (70.8%)**, **Validation 152 (15.0%)**, **Test 144 (14.2%)** with **0 leaked templates**, **0 leaked duplicate groups**, and **0 `dev_v1` overlaps in `test`**.
4. **Feature Leakage Guard**: `reference_answer`, `evaluation_status`, `source`, `difficulty_annotation`, and derived routing targets are strictly excluded from future inference-time router input features.

## 5. Reproduction & Expansion Commands

```powershell
# Rebuild & validate the 1,014-sample corpus (uses cached datasets/raw/ unless --refresh-public is passed)
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts\build_dataset.py
```

See [datasets/processed/dataset_card.md](file:///d:/Project2/datasets/processed/dataset_card.md) and [datasets/processed/dataset_manifest.json](file:///d:/Project2/datasets/processed/dataset_manifest.json) for checksums and exact category breakdowns.
