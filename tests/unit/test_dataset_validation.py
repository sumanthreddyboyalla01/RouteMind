"""Unit tests for benchmark dataset schema validation and dev_v1 integrity."""

from __future__ import annotations

from pathlib import Path
import pytest

from backend.evaluation.dataset import load_benchmark_dataset, summarize_dataset


def test_dev_v1_dataset_loads_and_is_balanced() -> None:
    dataset_path = Path("datasets/benchmarks/dev_v1.jsonl")
    items = load_benchmark_dataset(dataset_path)
    report = summarize_dataset(items, dataset_path)

    assert report.total_items == 60
    assert len(report.category_counts) == 6
    for category, count in report.category_counts.items():
        assert count == 10, f"Expected 10 items in {category}, got {count}"


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "dup.jsonl"
    line = (
        '{"id": "dup_1", "category": "arithmetic", "prompt": "1+1?", '
        '"reference_answer": 2, "verification_spec": {}, '
        '"evaluation_method": "numeric", "difficulty": "easy", '
        '"max_tokens": 64, "dataset_version": "test"}'
    )
    bad_file.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate item id"):
        load_benchmark_dataset(bad_file)


def test_classification_requires_allowed_labels(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_cls.jsonl"
    bad_file.write_text(
        '{"id": "cls_bad", "category": "text_classification", "prompt": "hi", '
        '"reference_answer": "positive", "verification_spec": {}, '
        '"evaluation_method": "classification", "difficulty": "easy", '
        '"max_tokens": 64, "dataset_version": "test"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="allowed_labels"):
        load_benchmark_dataset(bad_file)
