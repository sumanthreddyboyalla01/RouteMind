"""Benchmark dataset schema, loading, and validation utilities."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

TaskCategory = Literal[
    "arithmetic",
    "logical_reasoning",
    "text_classification",
    "information_extraction",
    "structured_json_generation",
    "basic_coding",
]

EvaluationMethod = Literal[
    "exact_match",
    "normalized_exact_match",
    "numeric",
    "classification",
    "json_valid",
    "structured_json_fields",
    "code_test_cases",
]

DifficultyLevel = Literal["easy", "medium", "hard"]


class BenchmarkItem(BaseModel):
    """Single verifiable evaluation example in a RouteMind JSONL dataset."""

    id: str = Field(min_length=1)
    category: TaskCategory
    prompt: str = Field(min_length=1)
    reference_answer: Any = None
    verification_spec: dict[str, Any] = Field(default_factory=dict)
    evaluation_method: EvaluationMethod
    difficulty: DifficultyLevel
    max_tokens: int = Field(default=256, ge=16, le=2048)
    dataset_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_method_requirements(self) -> BenchmarkItem:
        if self.evaluation_method == "classification":
            labels = self.verification_spec.get("allowed_labels")
            if not isinstance(labels, list) or not labels:
                raise ValueError(
                    f"Item '{self.id}': classification requires non-empty verification_spec.allowed_labels"
                )
            if self.reference_answer is None:
                raise ValueError(
                    f"Item '{self.id}': classification requires reference_answer"
                )
        elif self.evaluation_method in {"exact_match", "normalized_exact_match", "numeric"}:
            if self.reference_answer is None:
                raise ValueError(
                    f"Item '{self.id}': {self.evaluation_method} requires reference_answer"
                )
        elif self.evaluation_method == "structured_json_fields":
            has_keys = bool(self.verification_spec.get("required_keys"))
            has_vals = bool(self.verification_spec.get("expected_values"))
            if not (has_keys or has_vals):
                raise ValueError(
                    f"Item '{self.id}': structured_json_fields requires required_keys or expected_values"
                )
        elif self.evaluation_method == "code_test_cases":
            fn_name = self.verification_spec.get("function_name")
            cases = self.verification_spec.get("test_cases")
            if not isinstance(fn_name, str) or not fn_name.strip():
                raise ValueError(
                    f"Item '{self.id}': code_test_cases requires verification_spec.function_name"
                )
            if not isinstance(cases, list) or not cases:
                raise ValueError(
                    f"Item '{self.id}': code_test_cases requires non-empty verification_spec.test_cases"
                )
        return self


class DatasetValidationReport(BaseModel):
    """Summary returned after loading and validating a benchmark JSONL dataset."""

    dataset_path: str
    dataset_versions: list[str]
    total_items: int
    category_counts: dict[str, int]
    difficulty_counts: dict[str, int]
    evaluation_method_counts: dict[str, int]


def load_benchmark_dataset(path: str | Path) -> list[BenchmarkItem]:
    """Load and validate all items from a JSONL benchmark file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {dataset_path}")

    items: list[BenchmarkItem] = []
    seen_ids: set[str] = set()

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                raw_obj = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid JSON at {dataset_path}:{line_no}: {exc}"
                ) from exc

            try:
                item = BenchmarkItem.model_validate(raw_obj)
            except Exception as exc:
                raise ValueError(
                    f"Schema validation failed at {dataset_path}:{line_no}: {exc}"
                ) from exc

            if item.id in seen_ids:
                raise ValueError(
                    f"Duplicate item id '{item.id}' found at {dataset_path}:{line_no}"
                )
            seen_ids.add(item.id)
            items.append(item)

    if not items:
        raise ValueError(f"Benchmark dataset is empty: {dataset_path}")
    return items


def load_any_benchmark_items(path: str | Path) -> list[BenchmarkItem]:
    """Load either Phase 1 BenchmarkItem JSONL or Phase 2 DatasetSample JSONL as BenchmarkItem."""
    from backend.datasets.schema import DatasetSample

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {dataset_path}")

    items: list[BenchmarkItem] = []
    seen_ids: set[str] = set()
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                raw_obj = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {dataset_path}:{line_no}: {exc}") from exc

            if "sample_id" in raw_obj and "task_category" in raw_obj:
                sample = DatasetSample.model_validate(raw_obj)
                item = sample.to_benchmark_item()
                # Preserve exact Phase 2 category string in verification_spec metadata for reporting
                item = item.model_copy(
                    update={
                        "verification_spec": {
                            **item.verification_spec,
                            "_phase2_task_category": sample.task_category,
                            "_phase2_split": sample.split,
                        }
                    }
                )
            else:
                item = BenchmarkItem.model_validate(raw_obj)

            if item.id in seen_ids:
                raise ValueError(
                    f"Duplicate item id '{item.id}' found at {dataset_path}:{line_no}"
                )
            seen_ids.add(item.id)
            items.append(item)

    if not items:
        raise ValueError(f"Benchmark dataset is empty: {dataset_path}")
    return items


def summarize_dataset(items: list[BenchmarkItem], path: str | Path) -> DatasetValidationReport:
    """Compute summary statistics over validated BenchmarkItem entries."""
    versions = sorted({item.dataset_version for item in items})
    cat_counts = dict(sorted(Counter(item.category for item in items).items()))
    diff_counts = dict(sorted(Counter(item.difficulty for item in items).items()))
    method_counts = dict(sorted(Counter(item.evaluation_method for item in items).items()))
    return DatasetValidationReport(
        dataset_path=str(path),
        dataset_versions=versions,
        total_items=len(items),
        category_counts=cat_counts,
        difficulty_counts=diff_counts,
        evaluation_method_counts=method_counts,
    )
