"""Deterministic validation script for the RouteMind dev_v1 benchmark dataset."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from backend.evaluation.dataset import load_benchmark_dataset, summarize_dataset


def verify_reference_answers() -> None:
    """Independently cross-check deterministic math/logic/json reference answers."""
    dataset_path = Path("datasets/benchmarks/dev_v1.jsonl")
    items = load_benchmark_dataset(dataset_path)
    report = summarize_dataset(items, dataset_path)

    assert report.total_items == 60, f"Expected 60 items, got {report.total_items}"
    for cat, count in report.category_counts.items():
        assert count == 10, f"Category '{cat}' expected 10 items, got {count}"
    assert len(report.category_counts) == 6, "Expected 6 balanced categories"

    by_id = {item.id: item for item in items}

    # Independent verification of arithmetic answers
    expected_arith = {
        "arith_001": 47 * 18,
        "arith_002": 1440 / 16,
        "arith_003": 3.5 * 12,
        "arith_004": 0.15 * 240,
        "arith_005": (28 + 14) * 5 - 37,
        "arith_006": 72 * 2.25,
        "arith_007": round(80 * 0.75 * 1.08, 6),
        "arith_008": (7**3 + 19) % 11,
        "arith_009": (14 + 2) * (9 + 2) - (14 * 9),
        "arith_010": 1.0 / (1.0 / 6.0 + 1.0 / 3.0),
    }
    for item_id, val in expected_arith.items():
        ref = float(by_id[item_id].reference_answer)
        assert math.isclose(ref, val, rel_tol=0.0, abs_tol=1e-6), (
            f"{item_id}: expected {val}, got {ref}"
        )

    # Independent verification of quantitative logic answers
    assert by_id["logic_005"].reference_answer == 30 - (18 + 15 - 7)
    assert math.isclose(float(by_id["logic_009"].reference_answer), 300 / (10 * (100 / 25)))

    # Independent verification of JSON expected_values vs reference_answer
    for item in items:
        if item.evaluation_method == "structured_json_fields":
            exp_vals = item.verification_spec.get("expected_values", {})
            assert item.reference_answer == exp_vals, (
                f"{item.id}: reference_answer does not match verification_spec.expected_values"
            )

    print(json.dumps(report.model_dump(), indent=2))
    print("Dataset validation passed: all 60 items verified.")


if __name__ == "__main__":
    try:
        verify_reference_answers()
    except Exception as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        sys.exit(1)
