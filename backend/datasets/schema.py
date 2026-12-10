"""Phase 2 dataset schema and conversion helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.evaluation.dataset import BenchmarkItem, DifficultyLevel, EvaluationMethod

SplitName = Literal["train", "validation", "test", "unassigned"]


class DatasetSample(BaseModel):
    """Canonical Phase 2 sample schema with provenance, deduplication, and split metadata."""

    sample_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    source_license: str = Field(min_length=1)
    source_sample_id: str = Field(min_length=1)
    task_category: str = Field(min_length=1)
    task_subcategory: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    reference_answer: Any
    evaluation_method: EvaluationMethod
    difficulty_annotation: DifficultyLevel
    difficulty_annotation_method: str = Field(min_length=1)
    prompt_length: int = Field(ge=1)
    maximum_output_tokens: int = Field(ge=16, le=2048)
    template_family_id: str = Field(min_length=1)
    duplicate_group_id: str = Field(min_length=1)
    split: SplitName = "unassigned"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_sample_consistency(self) -> DatasetSample:
        if self.prompt_length != len(self.prompt):
            raise ValueError(
                f"Sample '{self.sample_id}': prompt_length ({self.prompt_length}) "
                f"must equal len(prompt) ({len(self.prompt)})"
            )
        ver_spec = self.metadata.get("verification_spec") or {}
        if self.evaluation_method == "classification":
            labels = ver_spec.get("allowed_labels")
            if not isinstance(labels, list) or not labels:
                raise ValueError(
                    f"Sample '{self.sample_id}': classification requires metadata.verification_spec.allowed_labels"
                )
        if self.evaluation_method in {"exact_match", "normalized_exact_match", "numeric", "classification"}:
            if self.reference_answer is None:
                raise ValueError(
                    f"Sample '{self.sample_id}': {self.evaluation_method} requires non-null reference_answer"
                )
        if self.evaluation_method == "structured_json_fields":
            has_keys = bool(ver_spec.get("required_keys"))
            has_vals = bool(ver_spec.get("expected_values"))
            if not (has_keys or has_vals):
                raise ValueError(
                    f"Sample '{self.sample_id}': structured_json_fields requires required_keys or expected_values"
                )
        return self

    def to_benchmark_item(self) -> BenchmarkItem:
        """Convert to Phase 1 BenchmarkItem for unified evaluation and runner execution."""
        # Map Phase 2 fine-grained categories to Phase 1 TaskCategory enum cleanly if needed,
        # while preserving original task_category on DatasetSample.
        cat_map = {
            "arithmetic_reasoning": "arithmetic",
            "logical_reasoning": "logical_reasoning",
            "natural_language_inference": "logical_reasoning",
            "text_classification": "text_classification",
            "information_extraction": "information_extraction",
            "structured_json_generation": "structured_json_generation",
            "reading_comprehension": "information_extraction",
            "constraint_satisfaction": "logical_reasoning",
            "multi_step_problem_solving": "arithmetic",
            "code_understanding": "basic_coding",
        }
        mapped_cat = cat_map.get(self.task_category, self.task_category)
        ver_spec = dict(self.metadata.get("verification_spec") or {})
        return BenchmarkItem(
            id=self.sample_id,
            category=mapped_cat,  # type: ignore[arg-type]
            prompt=self.prompt,
            reference_answer=self.reference_answer,
            verification_spec=ver_spec,
            evaluation_method=self.evaluation_method,
            difficulty=self.difficulty_annotation,
            max_tokens=self.maximum_output_tokens,
            dataset_version=self.dataset_version,
        )


def load_dataset_samples(path: str | Path) -> list[DatasetSample]:
    """Load and validate Phase 2 DatasetSample entries from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    samples: list[DatasetSample] = []
    seen_ids: set[str] = set()
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {file_path}:{line_no}: {exc}") from exc
            sample = DatasetSample.model_validate(obj)
            if sample.sample_id in seen_ids:
                raise ValueError(
                    f"Duplicate sample_id '{sample.sample_id}' at {file_path}:{line_no}"
                )
            seen_ids.add(sample.sample_id)
            samples.append(sample)

    if not samples:
        raise ValueError(f"Dataset file is empty: {file_path}")
    return samples


def save_dataset_samples(samples: list[DatasetSample], path: str | Path) -> Path:
    """Write DatasetSample entries deterministically to JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(sample.model_dump_json() + "\n")
    return out_path
