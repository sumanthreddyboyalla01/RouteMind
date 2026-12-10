# RouteMind Phase 5 Budget-Constrained Fallback & Recovery Engine

## 1. Architecture (`backend/recovery/`)

`FallbackController` (`controller.py`) executes bounded post-verification recovery **strictly inside the existing `ResourceAwareScheduler` slot** held by `InferenceOrchestrator.generate()`, eliminating scheduler re-entry deadlocks when `max_concurrent=1`.

---

## 2. Shared Per-Request Budgets (`RecoveryBudget`)

Every attempt shares the single immutable `RequestDeadline` anchored at request admission (never reset between attempts):
- **Maximum generation attempts**: `2` default (`1` initial + at most `1` recovery pass).
- **Maximum model transitions**: `1` default per request (`0` under `memory_constrained` profile).
- **Shared output token budget**: `total_output_token_budget` decremented cleanly after each attempt.
- **Duplicate action prevention**: `corrective_action_signature(model_id, action, prompt)` prevents running identical failed corrective prompts twice.
- **Hard ResourceGuard gate**: Every escalation/switch calls `ModelResidencyManager.prepare_model()` and fresh hardware state checks; `ResourceGuard` is never overridden.

---

## 3. Recovery Profiles (`DEFAULT_RECOVERY_PROFILES`)

| Profile | Max Attempts | Max Switches | Verification Mode | Behavior Notes |
| --- | ---: | ---: | --- | --- |
| `fast` | 1 | 0 | `advisory` | Zero retries or escalations. |
| `balanced` | 2 | 1 | `verified` | Same-model retry when cheap; switches only if utility justifies reload cost; solver fallback allowed for verified arithmetic. |
| `reliable` | 2 | 1 | `verified` | Abstains (`abstain_on_persistent_invalid=True`) if `INVALID` persists after recovery and no deterministic solver applies. |
| `memory_constrained` | 2 | 0 | `verified` | Blocks cross-model switches (`2560 MB` headroom margin); relies on resident retry, deterministic solver, or abstention. |

---

## 4. Corrective Prompts & Streaming Integrity

- **Untrusted Data Isolation (`corrective_prompts.py`)**: Deterministic templates isolate failure diagnostics (e.g., `corrective_invalid_json`, `corrective_missing_fields`, `corrective_arithmetic`, `corrective_extraction_grounding`, `corrective_truncation`, `corrective_constraint`, `corrective_syntax`) without using any commercial LLM or leaking benchmark reference answers.
- **Streaming Modes**:
  - **Verified Mode (`stream=False` or buffered)**: Buffers candidate tokens, verifies, executes recovery if needed, and measures `time_to_verified_answer_ms`.
  - **Interactive Streaming Mode (`stream=True`)**: Streams provisional tokens immediately (`time_to_first_provisional_token_ms`) and verifies upon completion; never silently mutates already displayed tokens (`recovery_decision = "return_unverified"` if chunks were emitted).
- **Solver Provenance**: When `return_deterministic_solver` fires, `final_model="deterministic_solver"` and `final_source="deterministic_solver"` keep solver outputs explicitly separate from `pure_llm_e2e_accuracy`.
