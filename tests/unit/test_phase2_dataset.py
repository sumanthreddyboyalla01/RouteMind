"""Unit tests for Phase 2 dataset schema, deduplication, grouped splitting, and leakage checks."""

from __future__ import annotations

from pathlib import Path
import pytest

from backend.datasets.quality import (
    deduplicate_and_group_samples,
    validate_no_split_leakage,
)
from backend.datasets.schema import DatasetSample, load_dataset_samples
from backend.datasets.splitter import split_dataset_grouped
from backend.evaluation.dataset import BenchmarkItem, load_benchmark_dataset


def _make_sample(
    sid: str,
    prompt: str,
    cat: str = "arithmetic_reasoning",
    tf: str | None = None,
    dg: str | None = None,
) -> DatasetSample:
    return DatasetSample(
        sample_id=sid,
        dataset_version="test_v2",
        source="synthetic_deterministic_generator",
        source_version="gen_v2",
        source_license="MIT",
        source_sample_id=sid,
        task_category=cat,
        task_subcategory="test_sub",
        prompt=prompt,
        reference_answer=42,
        evaluation_method="numeric",
        difficulty_annotation="easy",
        difficulty_annotation_method="rule_v1",
        prompt_length=len(prompt),
        maximum_output_tokens=64,
        template_family_id=tf or f"tf_{sid}",
        duplicate_group_id=dg or f"dg_{sid}",
        split="unassigned",
        metadata={"verification_spec": {"tolerance": 1e-6}},
    )


def test_dataset_sample_schema_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="prompt_length"):
        DatasetSample(
            sample_id="bad_len",
            dataset_version="v2",
            source="src",
            source_version="1",
            source_license="MIT",
            source_sample_id="bad_len",
            task_category="arithmetic_reasoning",
            task_subcategory="sub",
            prompt="hello",
            reference_answer=1,
            evaluation_method="numeric",
            difficulty_annotation="easy",
            difficulty_annotation_method="rule",
            prompt_length=99,
            maximum_output_tokens=64,
            template_family_id="tf1",
            duplicate_group_id="dg1",
            metadata={},
        )


def test_dedup_and_near_duplicate_grouping() -> None:
    s1 = _make_sample("s1", "Compute 12 * 14 + 5 for cluster node alpha.")
    s2 = _make_sample("s2", "Compute 12 * 14 + 5 for cluster node alpha.")  # exact dup
    s3 = _make_sample("s3", "compute 12 14 5 for cluster node alpha!")     # normalized dup
    s4 = _make_sample("s4", "Compute 12 * 14 + 5 for cluster node alphaz.")  # near-dup (not identical normalized)
    s5 = _make_sample("s5", "Extract the email ops@routemind.dev from log 99.")

    cleaned, report = deduplicate_and_group_samples([s1, s2, s3, s4, s5], near_duplicate_threshold=0.75)
    assert report.raw_count == 5
    assert report.exact_duplicates_removed == 1
    assert report.normalized_duplicates_removed == 1
    assert report.unique_count == 3
    assert report.near_duplicate_groups == 1
    by_id = {s.sample_id: s for s in cleaned}
    assert by_id["s1"].duplicate_group_id == by_id["s4"].duplicate_group_id
    assert by_id["s1"].duplicate_group_id != by_id["s5"].duplicate_group_id


def test_grouped_splitting_prevents_template_and_dev_leakage() -> None:
    samples = []
    for i in range(40):
        # 20 template families with 2 items each
        tf = f"fam_{i // 2}"
        prompt = f"Unique problem statement #{i} with payload {i * 37 + 11}."
        samples.append(_make_sample(f"id_{i}", prompt, cat="arithmetic_reasoning" if i < 20 else "logical_reasoning", tf=tf))

    dev_item = BenchmarkItem(
        id="dev_1",
        category="arithmetic",
        prompt=samples[0].prompt,
        reference_answer=42,
        verification_spec={},
        evaluation_method="numeric",
        difficulty="easy",
        max_tokens=64,
        dataset_version="dev_v1",
    )

    deduped, _ = deduplicate_and_group_samples(samples, dev_items=[dev_item])
    split_samples = split_dataset_grouped(deduped, seed=42)
    leakage = validate_no_split_leakage(split_samples, dev_items=[dev_item])

    assert leakage["passed"] is True
    assert leakage["leaked_template_families"] == 0
    assert leakage["leaked_duplicate_groups"] == 0
    assert leakage["dev_v1_test_overlaps"] == []
    # Check sample overlapping dev_v1 was pinned out of test
    s0 = next(s for s in split_samples if s.sample_id == "id_0")
    assert s0.split != "test"


def test_built_phase2_corpus_integrity_and_zero_leakage() -> None:
    corpus_path = Path("datasets/processed/corpus.jsonl")
    dev_path = Path("datasets/benchmarks/dev_v1.jsonl")
    samples = load_dataset_samples(corpus_path)
    dev_items = load_benchmark_dataset(dev_path)

    assert len(samples) >= 950
    leakage = validate_no_split_leakage(samples, dev_items=dev_items)
    assert leakage["passed"] is True
    assert leakage["leaked_template_families"] == 0
    assert leakage["leaked_duplicate_groups"] == 0
    assert leakage["dev_v1_test_overlaps"] == []
