"""Failure-mode taxonomy analysis for Phase 3 benchmark validity auditing."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Literal

from benchmarks.reporting import BenchmarkRecord

FailureMode = Literal[
    "correct",
    "truncated_output",
    "answer_format_or_instruction_failure",
    "semantic_error",
    "unevaluated",
    "timeout_failure",
    "resource_failure",
    "runtime_error",
]


def classify_failure_mode(rec: BenchmarkRecord) -> FailureMode:
    """Classify a BenchmarkRecord into an explicit outcome/failure category."""
    if not rec.inference_success:
        err = (rec.error_type or "").lower()
        msg = (rec.error_message or "").lower()
        if "timeout" in err or "timeout" in msg:
            return "timeout_failure"
        if "cancel" in err or "resource" in err or "memory" in msg or "guard" in msg:
            return "resource_failure"
        return "runtime_error"

    if rec.evaluation_status == "correct":
        return "correct"
    if rec.evaluation_status == "unevaluated":
        return "unevaluated"

    # Inference completed and was marked incorrect: diagnose why
    if rec.done_reason == "length":
        return "truncated_output"

    reason = (rec.evaluation_reason or "").lower()
    resp_norm = re.sub(r"[\s`*_\"']+", " ", rec.response_text or "").strip().lower()
    ref_str = "" if rec.reference_answer is None else str(rec.reference_answer).strip().lower()

    if (
        rec.extracted_answer is None
        or "invalid json" in reason
        or "could not extract" in reason
        or "not found in response" in reason
        or "not valid json" in reason
    ):
        return "answer_format_or_instruction_failure"

    if ref_str and ref_str in resp_norm and str(rec.extracted_answer).strip().lower() != ref_str:
        return "answer_format_or_instruction_failure"

    return "semantic_error"


def summarize_failure_taxonomy(records: list[BenchmarkRecord]) -> dict[str, Any]:
    """Summarize failure taxonomy per model and across categories."""
    by_model: dict[str, list[BenchmarkRecord]] = defaultdict(list)
    for r in records:
        by_model[r.model].append(r)

    summary: dict[str, Any] = {}
    for model_id, m_recs in sorted(by_model.items()):
        counts: Counter[str] = Counter()
        token_counts_correct: list[int] = []
        token_counts_incorrect: list[int] = []
        token_counts_truncated: list[int] = []
        by_cat: dict[str, Counter[str]] = defaultdict(Counter)

        for r in m_recs:
            mode = classify_failure_mode(r)
            counts[mode] += 1
            cat = r.task_category or r.category
            by_cat[cat][mode] += 1
            if r.eval_count is not None:
                if mode == "correct":
                    token_counts_correct.append(r.eval_count)
                elif mode == "truncated_output":
                    token_counts_truncated.append(r.eval_count)
                elif mode in ("answer_format_or_instruction_failure", "semantic_error"):
                    token_counts_incorrect.append(r.eval_count)

        total = len(m_recs)
        summary[model_id] = {
            "total_records": total,
            "mode_counts": dict(counts),
            "mode_rates": {k: v / total for k, v in sorted(counts.items())} if total else {},
            "mean_output_tokens_correct": (
                sum(token_counts_correct) / len(token_counts_correct)
                if token_counts_correct
                else None
            ),
            "mean_output_tokens_incorrect_non_truncated": (
                sum(token_counts_incorrect) / len(token_counts_incorrect)
                if token_counts_incorrect
                else None
            ),
            "mean_output_tokens_truncated": (
                sum(token_counts_truncated) / len(token_counts_truncated)
                if token_counts_truncated
                else None
            ),
            "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
        }
    return summary
