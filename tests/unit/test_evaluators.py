"""Unit tests for all independent task-specific evaluation methods."""

from __future__ import annotations

from backend.evaluation.dataset import BenchmarkItem
from backend.evaluation.evaluator import evaluate_response


def _make_item(**kwargs) -> BenchmarkItem:
    defaults = {
        "id": "test_001",
        "category": "arithmetic",
        "prompt": "Prompt",
        "reference_answer": "42",
        "verification_spec": {},
        "evaluation_method": "exact_match",
        "difficulty": "easy",
        "max_tokens": 128,
        "dataset_version": "test_v1",
    }
    defaults.update(kwargs)
    return BenchmarkItem(**defaults)


def test_exact_and_normalized_exact_match() -> None:
    exact_item = _make_item(evaluation_method="exact_match", reference_answer="2026-11-14")
    assert evaluate_response(exact_item, " 2026-11-14 ").status == "correct"
    assert evaluate_response(exact_item, "Date: 2026-11-14").status == "incorrect"

    norm_item = _make_item(
        evaluation_method="normalized_exact_match", reference_answer="Northstar Robotics"
    )
    assert evaluate_response(norm_item, "Answer: northstar robotics.").status == "correct"
    assert evaluate_response(norm_item, "Acme Corp").status == "incorrect"


def test_numeric_evaluator() -> None:
    item = _make_item(
        evaluation_method="numeric",
        reference_answer=64.8,
        verification_spec={"tolerance": 1e-4},
    )
    assert evaluate_response(item, "64.8").status == "correct"
    assert evaluate_response(item, "Step 1: 60\nAnswer: 64.80").status == "correct"
    assert evaluate_response(item, "\\boxed{64.8}").status == "correct"
    assert evaluate_response(item, "No number here").status == "incorrect"
    assert evaluate_response(item, "65.0").status == "incorrect"

    large_item = _make_item(evaluation_method="numeric", reference_answer=1250)
    assert evaluate_response(large_item, "1,250").status == "correct"


def test_classification_evaluator() -> None:
    item = _make_item(
        category="text_classification",
        evaluation_method="classification",
        reference_answer="negative",
        verification_spec={"allowed_labels": ["positive", "negative", "neutral"]},
    )
    assert evaluate_response(item, "negative").status == "correct"
    assert evaluate_response(item, "Sentiment: Negative.").status == "correct"
    assert evaluate_response(item, "positive").status == "incorrect"
    # Ambiguous response naming multiple labels must not pass
    assert (
        evaluate_response(item, "It could be positive or negative.").status == "incorrect"
    )


def test_json_valid_and_structured_json_fields() -> None:
    valid_item = _make_item(
        category="structured_json_generation",
        evaluation_method="json_valid",
        reference_answer=["cpu", "ram"],
    )
    res_fenced = evaluate_response(valid_item, '```json\n["cpu", "ram"]\n```')
    assert res_fenced.status == "correct"
    assert res_fenced.details["used_markdown_fence"] is True
    assert evaluate_response(valid_item, "not json").status == "incorrect"

    struct_item = _make_item(
        category="structured_json_generation",
        evaluation_method="structured_json_fields",
        reference_answer={"port": 8080, "active": True, "server": "gpu-01"},
        verification_spec={
            "required_keys": ["server", "port", "active"],
            "expected_types": {"server": "str", "port": "int", "active": "bool"},
            "expected_values": {"server": "gpu-01", "port": 8080, "active": True},
        },
    )
    assert (
        evaluate_response(
            struct_item, '{"server": "GPU-01", "port": 8080, "active": true}'
        ).status
        == "correct"
    )
    # Python bool is a subclass of int; verify evaluator rejects bool for 'int' field
    bool_trap = evaluate_response(
        struct_item, '{"server": "gpu-01", "port": true, "active": true}'
    )
    assert bool_trap.status == "incorrect"
    assert "port" in bool_trap.details["type_mismatches"]


def test_code_evaluation_deferred_without_sandbox() -> None:
    code_item = _make_item(
        category="basic_coding",
        evaluation_method="code_test_cases",
        reference_answer=None,
        verification_spec={
            "function_name": "add_two",
            "test_cases": [{"args": [1, 2], "expected": 3}],
        },
    )
    # Even if candidate code attempts side effects, it must NEVER be executed on host
    candidate = "```python\nimport os\ndef add_two(a, b):\n    return a + b\n```"
    res = evaluate_response(code_item, candidate, allow_docker_sandbox=False)
    assert res.status == "unevaluated"
    assert res.passed is None
    assert res.score is None
    assert res.details["execution_deferred"] is True
    assert res.details["syntax_valid"] is True
    assert res.details["function_found"] is True
