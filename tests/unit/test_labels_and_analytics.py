"""Unit tests for model performance label export, Pareto routing targets, and analytics."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from backend.datasets.schema import DatasetSample, save_dataset_samples
from backend.evaluation.labels import (
    ModelPerformanceLabel,
    build_routing_targets,
    compute_pareto_frontier,
    export_labels_and_targets,
)
from benchmarks.analytics import compute_cross_model_analytics, write_analytics_report


def _lbl(
    sid: str,
    model: str,
    status: str = "completed",
    eval_status: str = "correct",
    score: float | None = 1.0,
    lat: float | None = 100.0,
    ram: float | None = 4000.0,
    avail: float | None = 6000.0,
) -> ModelPerformanceLabel:
    return ModelPerformanceLabel(
        sample_id=sid,
        model_id=model,
        model_digest="sha256:test",
        split="train",
        response_status=status,
        evaluation_status=eval_status,
        correctness_score=score,
        task_success=(score == 1.0) if score is not None else None,
        inference_latency_ms=lat,
        time_to_first_token_ms=None,
        prompt_tokens=10,
        output_tokens=5,
        tokens_per_second=None,
        model_load_duration_ms=None,
        sampled_peak_ram_mb=ram,
        memory_before_inference_mb=ram,
        available_ram_mb=avail,
        cpu_utilization=30.0,
        runtime_configuration={"execution_mode": "warm"},
        experiment_id="exp_1",
        repetition_id=1,
    )


def test_pareto_frontier_and_routing_targets_with_abstention() -> None:
    frontier = compute_pareto_frontier(
        [
            {"model_id": "small", "correctness_score": 1.0, "latency_ms": 100.0, "resource_mb": 4000.0},
            {"model_id": "large", "correctness_score": 1.0, "latency_ms": 300.0, "resource_mb": 7000.0},
        ]
    )
    assert frontier == ["small"]

    labels = [
        # s1: both correct, small is faster & lighter
        _lbl("s1", "m_small", score=1.0, lat=120.0, ram=3500.0),
        _lbl("s1", "m_large", score=1.0, lat=450.0, ram=6000.0),
        # s2: only large correct
        _lbl("s2", "m_small", eval_status="incorrect", score=0.0, lat=110.0, ram=3500.0),
        _lbl("s2", "m_large", eval_status="correct", score=1.0, lat=420.0, ram=6000.0),
        # s3: neither correct -> abstain_none_correct
        _lbl("s3", "m_small", eval_status="incorrect", score=0.0, lat=100.0, ram=3500.0),
        _lbl("s3", "m_large", eval_status="incorrect", score=0.0, lat=400.0, ram=6000.0),
        # s4: missing large -> abstain_insufficient_evidence
        _lbl("s4", "m_small", eval_status="correct", score=1.0, lat=100.0, ram=3500.0),
    ]

    targets = build_routing_targets(labels, candidate_models=["m_small", "m_large"])
    by_id = {t.sample_id: t for t in targets}

    assert by_id["s1"].target_status == "routable"
    assert by_id["s1"].fastest_correct_model == "m_small"
    assert by_id["s1"].pareto_frontier_candidates == ["m_small"]

    assert by_id["s2"].target_status == "routable"
    assert by_id["s2"].fastest_correct_model == "m_large"
    assert by_id["s2"].pareto_frontier_candidates == ["m_large", "m_small"]

    assert by_id["s3"].target_status == "abstain_none_correct"
    assert by_id["s3"].no_correct_model is True
    assert by_id["s3"].fastest_correct_model is None

    assert by_id["s4"].target_status == "abstain_insufficient_evidence"
    assert by_id["s4"].insufficient_evidence is True


def test_export_referential_integrity_check_and_analytics_svg(tmp_path: Path) -> None:
    sample = DatasetSample(
        sample_id="s1",
        dataset_version="v2",
        source="src",
        source_version="1",
        source_license="MIT",
        source_sample_id="s1",
        task_category="arithmetic_reasoning",
        task_subcategory="sub",
        prompt="What is 2+2?",
        reference_answer=4,
        evaluation_method="numeric",
        difficulty_annotation="easy",
        difficulty_annotation_method="rule",
        prompt_length=12,
        maximum_output_tokens=32,
        template_family_id="tf1",
        duplicate_group_id="dg1",
        split="train",
        metadata={"verification_spec": {}},
    )
    corpus_path = tmp_path / "corpus.jsonl"
    save_dataset_samples([sample], corpus_path)

    exp_dir = tmp_path / "exp_bad"
    exp_dir.mkdir()
    (exp_dir / "config.json").write_text(json.dumps({"experiment_id": "exp_bad"}), encoding="utf-8")
    (exp_dir / "records.jsonl").write_text(
        json.dumps(
            {
                "experiment_id": "exp_bad",
                "timestamp_utc": "2026-12-09T00:00:00Z",
                "model": "m1",
                "runtime": "ollama",
                "execution_mode": "warm",
                "repetition": 1,
                "item_id": "missing_id",
                "category": "arithmetic",
                "difficulty": "easy",
                "dataset_version": "v2",
                "evaluation_method": "numeric",
                "prompt_chars": 10,
                "inference_success": True,
                "end_to_end_latency_ms": 50.0,
                "evaluation_status": "correct",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Referential integrity error"):
        export_labels_and_targets([exp_dir], corpus_path, tmp_path / "out", ["m1"])

    labels = [_lbl("s1", "m1", score=1.0, lat=100.0), _lbl("s1", "m2", score=0.0, eval_status="incorrect", lat=300.0)]
    targets = build_routing_targets(labels, ["m1", "m2"], {"s1": sample})
    res = write_analytics_report(labels, targets, {"s1": sample}, tmp_path / "analytics")
    assert Path(res["report_md"]).exists()
    assert Path(res["summary_json"]).exists()
    assert len(res["plots"]) >= 3
    assert res["analytics"]["offline_oracle_upper_bound"]["oracle_accuracy"] == pytest.approx(1.0)


def test_offline_oracle_separates_answered_attempted_and_abstention() -> None:
    sample_1 = DatasetSample(
        sample_id="s1",
        dataset_version="v2",
        source="src",
        source_version="1",
        source_license="MIT",
        source_sample_id="s1",
        task_category="arithmetic_reasoning",
        task_subcategory="sub",
        prompt="2+2?",
        reference_answer=4,
        evaluation_method="numeric",
        difficulty_annotation="easy",
        difficulty_annotation_method="rule",
        prompt_length=4,
        maximum_output_tokens=32,
        template_family_id="tf1",
        duplicate_group_id="dg1",
        split="train",
        metadata={"verification_spec": {}},
    )
    sample_2 = sample_1.model_copy(update={"sample_id": "s2", "source_sample_id": "s2", "duplicate_group_id": "dg2"})

    labels = [
        _lbl("s1", "m_small", score=1.0, lat=100.0, ram=800.0),
        _lbl("s1", "m_large", score=1.0, lat=300.0, ram=1500.0),
        # Neither model correct on s2; m_small is faster fallback
        _lbl("s2", "m_small", eval_status="incorrect", score=0.0, lat=500.0, ram=800.0),
        _lbl("s2", "m_large", eval_status="incorrect", score=0.0, lat=900.0, ram=1500.0),
    ]
    targets = build_routing_targets(labels, ["m_small", "m_large"], {"s1": sample_1, "s2": sample_2})
    analytics = compute_cross_model_analytics(labels, targets, {"s1": sample_1, "s2": sample_2})
    orc = analytics["offline_oracle_upper_bound"]

    assert orc["comparable_queries"] == 2
    assert orc["routable_queries"] == 1
    assert orc["abstain_none_correct_queries"] == 1
    assert orc["abstention_frequency"] == pytest.approx(0.5)
    assert orc["oracle_correct_response_coverage"] == pytest.approx(0.5)
    assert orc["oracle_answered_accuracy"] == pytest.approx(1.0)
    assert orc["full_workload_policy_accuracy"] == pytest.approx(0.5)
    assert orc["oracle_answered_query_mean_latency_ms"] == pytest.approx(100.0)
    assert orc["oracle_attempted_query_mean_latency_ms"] == pytest.approx(300.0)
    assert orc["oracle_selections_answered_only"] == {"m_small": 1}
    assert orc["oracle_selections_with_fallback"] == {"m_small": 2}
