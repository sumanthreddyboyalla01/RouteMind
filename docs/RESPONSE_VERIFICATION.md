# RouteMind Phase 5 Response Verification Architecture

## 1. Design Principles & Safety Boundaries

`backend/verification/` performs deterministic, post-generation quality and structural checks strictly at runtime **without** touching benchmark reference answers, calling external commercial APIs, or executing arbitrary generated code on the host.

Core distinctions enforced by `VerificationResult` (`backend/verification/base.py`):
- **Format Validity vs. Semantic Verification**: `format_valid` (`bool | None`) is stored independently from `semantic_verified` (`bool`). Valid JSON syntax or valid Python AST syntax **never** sets `semantic_verified=True`.
- **Explicit Result States**: `VERIFIED`, `INVALID`, `UNCERTAIN`, `UNSUPPORTED`, `ERROR`.
- **No False Confidence on Open-Ended Tasks**: Unsupported or ungroundable prompts return `UNCERTAIN` (`scope="format_only_not_factual"`) or `UNSUPPORTED`, never `VERIFIED`.

---

## 2. Implemented Verifiers (`VerificationRegistry`)

| Module | Scope | Guarantee / Limitation |
| --- | --- | --- |
| `GeneralResponseVerifier` (`general.py`) | Empty output, `done_reason="length"` truncation, repeated 4-grams/lines, control/U+FFFD corruption, explicit format constraints | Returns `INVALID` on structural errors, or `UNCERTAIN` (`format_only_not_factual`) when format passes; not factual verification. |
| `ArithmeticVerifier` (`arithmetic.py`) | Bounded AST-whitelisted arithmetic (`+ - * / // % **`, node limit `64`, expr limit `180` chars, `|exp| <= 16`) & simple binary word arithmetic | Never uses `eval()`/`exec()`. Computes deterministic reference value cleanly tagged separately from LLM output; rejects unparseable multi-sentence word problems (`UNSUPPORTED`). |
| `StructuredJsonVerifier` (`structured_json.py`) | JSON parsing, markdown fence rules, required keys, strict JSON types (`bool != int`), explicit value constraints | Structural schema pass yields `UNCERTAIN` unless paired with source-extraction grounding or explicit value constraints. |
| `ExtractionVerifier` (`extraction.py`) | Verifies extracted identifiers, codes, or strings appear verbatim/normalized inside supplied `source_text` | Checks grounding against supplied context only; cannot verify external world truth. |
| `ConstraintSatisfactionVerifier` (`constraints.py`) | Ascending/descending numeric ordering, sum targets, range bounds, distinct items, min/max words, include/exclude tokens | Deterministic over explicit supported constraints only. |
| `ClassificationLabelVerifier` (`constraints.py`) | Validates single unambiguous match within `allowed_labels` | Returns `UNCERTAIN` when label matches cleanly (semantic label accuracy unknown without oracle). |
| `CodeSyntaxVerifier` (`constraints.py`) | Static Python `ast.parse()` and requested function signature check | Never executes untrusted code on host; returns `UNCERTAIN` (`syntax_only_not_functional`) on valid AST. |
| `SemanticGroundingVerifier` (`semantic.py`) | Advisory numerical contradiction & optional MiniLM cosine + negation polarity overlap against supplied source | Disabled for general factual truth; embedding similarity does not prove entailment. |

---

## 3. Failure Taxonomy (`backend/verification/taxonomy.py`)

Separates **operational/runtime** failures (`low_predicted_confidence`, `resource_exhaustion`, `runtime_failure`, `timeout`) from **response/verification** failures (`empty_response`, `formatting_violation`, `invalid_json`, `missing_required_fields`, `invalid_numerical_answer`, `constraint_violation`, `unsupported_extracted_info`, `repetition`, `truncation`, `syntax_error`, `semantic_inconsistency`, `unsupported_verification`, `unverified_factual_statement`).
