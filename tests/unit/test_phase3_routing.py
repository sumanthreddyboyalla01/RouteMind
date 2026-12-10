"""Unit tests for Phase 3 embeddings, features, calibration, neural router, and policy."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from backend.datasets.schema import DatasetSample
from backend.embeddings.cache import PersistentEmbeddingCache, compute_embedding_cache_key
from backend.embeddings.provider import TfidfSvdEmbeddingProvider
from backend.evaluation.labels import ModelPerformanceLabel
from backend.features.extractor import (
    CandidateModelMetadata,
    HardwareContext,
    compute_candidate_training_priors,
    default_candidate_catalog,
    extract_lexical_features,
)
from backend.features.preprocessing import FeaturePreprocessor
from backend.features.schema import FeatureSchema, validate_no_leakage_features
from backend.routing.baselines import (
    AlwaysModelPredictor,
    QueryLengthHeuristicPredictor,
    RandomPredictor,
    ResourceAwareHeuristicPredictor,
    SklearnCorrectnessRouter,
)
from backend.routing.calibration import (
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
)
from backend.routing.neural_router import NumpyMultiTaskMLP
from backend.routing.policy import (
    CandidatePrediction,
    RoutingPolicy,
    RoutingPolicyConfig,
)
from backend.routing.predictor import RouterPredictor
from training.dataset import PairedObservationDataset, assemble_split_dataset
from training.export import export_router_bundle
from training.losses import MaskedMultiTaskLoss, MultiTaskLossWeights
from training.model import MultiTaskRouterNet
from training.trainer import TrainingConfig, train_multitask_router


def test_feature_extraction_determinism_and_leakage_guard() -> None:
    prompt = "Calculate 12 * 5 + 3 and reply ONLY with the number."
    f1 = extract_lexical_features(prompt)
    f2 = extract_lexical_features(prompt)
    assert f1 == f2
    assert f1["char_length"] == float(len(prompt))
    assert f1["has_strict_format_instruction"] == 1.0
    assert extract_lexical_features("")["char_length"] == 0.0

    with pytest.raises(ValueError, match="Data leakage violation"):
        validate_no_leakage_features(["char_length", "reference_answer"])
    with pytest.raises(ValueError, match="Data leakage violation"):
        validate_no_leakage_features(["fastest_correct_model"])
    with pytest.raises(ValueError, match="Data leakage violation"):
        validate_no_leakage_features(["inference_latency_ms"])


def test_embedding_cache_roundtrip_and_tfidf_svd_fit(tmp_path: Path) -> None:
    cache = PersistentEmbeddingCache(tmp_path / "emb.sqlite")
    k1 = compute_embedding_cache_key("hello world", "tfidf-svd", "v1")
    k2 = compute_embedding_cache_key("hello world", "tfidf-svd", "v2")
    assert k1 != k2

    texts = [
        "Solve 2 + 2 = ?",
        "Classify the sentiment of this review as positive or negative.",
        "Return valid JSON with fields name and score.",
        "def f(x): return x * 2",
        "Premise: Dogs sleep. Hypothesis: Animals rest.",
        "Extract email ops@routemind.dev from text.",
    ]
    emb = TfidfSvdEmbeddingProvider(n_components=4, cache=cache).fit(texts)
    res1 = emb.embed_texts(texts, use_cache=True)
    assert res1.cache_hits == 0
    assert res1.cache_misses == len(texts)
    assert res1.vectors.shape == (len(texts), emb.embedding_dim)

    res2 = emb.embed_texts(texts, use_cache=True)
    assert res2.cache_hits == len(texts)
    assert res2.cache_misses == 0
    np.testing.assert_allclose(res1.vectors, res2.vectors, atol=1e-6)

    # Empty string handled cleanly without crash
    empty_vec = emb.embed_query("", use_cache=True)
    assert np.allclose(empty_vec, 0.0)

    # Save and reload without refitting
    saved = emb.save(tmp_path / "tfidf_svd")
    loaded = TfidfSvdEmbeddingProvider.load(saved, cache=cache)
    res3 = loaded.embed_texts(texts, use_cache=False)
    np.testing.assert_allclose(res1.vectors, res3.vectors, atol=1e-5)


def test_training_only_normalization_and_priors() -> None:
    schema = FeatureSchema.build("tfidf-svd", "v1", 4)
    prep = FeaturePreprocessor(schema)

    train_prompts = ["1 + 1", "20 * 400 + 12345"]
    tr_emb = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    hw = [
        HardwareContext(available_ram_mb=5000.0, total_ram_mb=16000.0),
        HardwareContext(available_ram_mb=6000.0, total_ram_mb=16000.0),
    ]
    cat = default_candidate_catalog()
    cands = [cat["qwen2.5:0.5b"], cat["qwen2.5:1.5b"]]
    X_tr = prep.build_raw_matrix(train_prompts, tr_emb, hw, cands)
    prep.fit(X_tr)

    # Unseen extreme test value must NOT shift training means/stds
    orig_means = prep._means.copy()
    test_raw = prep.build_raw_matrix(["x" * 500], np.zeros((1, 4), dtype=np.float32), hw[:1], cands[:1])
    # Insert NaN to test training-mean imputation
    test_raw[0, 0] = float("nan")
    bundle = prep.transform(test_raw)
    assert np.all(np.isfinite(bundle.X))
    np.testing.assert_allclose(prep._means, orig_means)

    # Training priors must ignore validation labels!
    lbls = [
        ModelPerformanceLabel(
            sample_id="s_tr",
            model_id="qwen2.5:0.5b",
            split="train",
            response_status="completed",
            evaluation_status="correct",
            correctness_score=1.0,
            task_success=True,
            inference_latency_ms=100.0,
            sampled_peak_process_tree_private_mb=700.0,
            experiment_id="e1",
            repetition_id=1,
        ),
        ModelPerformanceLabel(
            sample_id="s_val",
            model_id="qwen2.5:0.5b",
            split="validation",
            response_status="completed",
            evaluation_status="incorrect",
            correctness_score=0.0,
            task_success=False,
            inference_latency_ms=9999.0,
            sampled_peak_process_tree_private_mb=5000.0,
            experiment_id="e1",
            repetition_id=1,
        ),
    ]
    priors = compute_candidate_training_priors(lbls, cat)
    assert priors["qwen2.5:0.5b"].hist_accuracy == pytest.approx(1.0)
    assert priors["qwen2.5:0.5b"].hist_mean_latency_ms == pytest.approx(100.0)


def test_split_integrity_guard_rejects_cross_split_leakage() -> None:
    sample = DatasetSample(
        sample_id="s1",
        dataset_version="v2",
        source="src",
        source_version="1",
        source_license="MIT",
        source_sample_id="s1",
        task_category="arithmetic_reasoning",
        task_subcategory="add",
        prompt="1+1?",
        reference_answer=2,
        evaluation_method="numeric",
        difficulty_annotation="easy",
        difficulty_annotation_method="rule",
        prompt_length=4,
        maximum_output_tokens=16,
        template_family_id="tf1",
        duplicate_group_id="dg1",
        split="train",
        metadata={},
    )
    bad_label = ModelPerformanceLabel(
        sample_id="s1",
        model_id="qwen2.5:0.5b",
        split="test",  # Mismatched split!
        response_status="completed",
        evaluation_status="correct",
        correctness_score=1.0,
        experiment_id="e1",
        repetition_id=1,
    )
    with pytest.raises(ValueError, match="Split mismatch"):
        assemble_split_dataset(
            "train", [sample], [bad_label], ["qwen2.5:0.5b"], default_candidate_catalog()
        )


def test_multitask_loss_masking_and_torch_numpy_equivalence() -> None:
    torch.manual_seed(42)
    net = MultiTaskRouterNet(input_dim=12, proj_dim=16, hidden1=16, hidden2=8, dropout=0.0)
    net.eval()

    x = torch.randn(4, 12, dtype=torch.float32)
    with torch.no_grad():
        tq, tl, tm = net(x)

    assert tq.shape == (4,)
    assert tl.shape == (4,)
    assert tm.shape == (4,)

    # Masked loss must ignore NaNs / missing telemetry cleanly without NaN gradients
    loss_fn = MaskedMultiTaskLoss(MultiTaskLossWeights())
    yq = torch.tensor([1.0, 0.0, 1.0, 0.0])
    mq = torch.tensor([True, True, True, False])
    yl = torch.tensor([6.0, 7.0, 99999.0, 5.0])  # Index 2 masked out!
    ml = torch.tensor([True, True, False, True])
    ym = torch.tensor([800.0, 99999.0, 1500.0, 900.0])  # Index 1 masked out!
    mm = torch.tensor([True, False, True, True])
    total, bkd = loss_fn(tq, tl, tm, yq, mq, yl, ml, ym, mm)
    assert math.isfinite(float(total.item()))
    assert all(math.isfinite(v) for v in bkd.values())

    # NumpyMultiTaskMLP must match PyTorch forward pass closely (including scaled heads)
    net_scaled = MultiTaskRouterNet(
        input_dim=12, proj_dim=16, hidden1=16, hidden2=8, dropout=0.0,
        lat_offset=6.2, lat_scale=1.1, mem_offset=1200.0, mem_scale=380.0,
    ).eval()
    with torch.no_grad():
        sq, sl, sm = net_scaled(x)
    np_mlp = NumpyMultiTaskMLP(weights=net_scaled.export_numpy_weights(), config=net_scaled.config)
    nq, nl, nm = np_mlp.forward_batch(x.numpy())
    np.testing.assert_allclose(nq, sq.numpy(), atol=1e-5)
    np.testing.assert_allclose(nl, sl.numpy(), atol=1e-4)
    np.testing.assert_allclose(nm, sm.numpy(), atol=1e-3)


def test_calibration_and_routing_policy_constraints() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 3.0, size=100)
    probs_true = 1.0 / (1.0 + np.exp(-logits * 0.5))
    y = rng.binomial(1, probs_true).astype(float)

    raw_probs = 1.0 / (1.0 + np.exp(-logits))
    ece_before, _ = expected_calibration_error(y, raw_probs)
    scaler = TemperatureScaler().fit(logits, y)
    assert scaler.fitted is True
    cal_probs = scaler.predict_proba(logits)
    ece_after, _ = expected_calibration_error(y, cal_probs)
    assert brier_score(y, cal_probs) <= brier_score(y, raw_probs) + 0.02
    assert ece_after <= ece_before + 0.02

    # Policy hardware feasibility & confidence abstention & deterministic tie-breaking
    policy = RoutingPolicy(
        RoutingPolicyConfig(
            mode="balanced",
            min_confidence_threshold=0.60,
            allow_fallback_below_confidence=False,
        )
    )
    low_ram_hw = HardwareContext(available_ram_mb=1700.0, total_ram_mb=16000.0)
    preds = [
        CandidatePrediction(
            model_id="qwen2.5:0.5b",
            p_correct_raw=0.70,
            p_correct_calibrated=0.70,
            pred_log_latency=math.log1p(500.0),
            pred_latency_ms=500.0,
            pred_memory_mb=850.0,
        ),
        CandidatePrediction(
            model_id="qwen2.5:1.5b",
            p_correct_raw=0.90,
            p_correct_calibrated=0.90,
            pred_log_latency=math.log1p(400.0),
            pred_latency_ms=400.0,
            pred_memory_mb=1550.0,
        ),
    ]
    # Under min_available_ram_mb=2048 default policy & unloaded candidates, both fail ResourceGuard!
    dec_blocked = policy.select(preds, low_ram_hw, default_candidate_catalog())
    assert dec_blocked.abstained is True
    assert dec_blocked.abstention_reason == "no_feasible_model"

    # Adequate RAM, low confidence -> low_confidence abstention
    ok_hw = HardwareContext(available_ram_mb=6500.0, total_ram_mb=16000.0)
    low_conf = [
        preds[0].model_copy(update={"p_correct_calibrated": 0.40}),
        preds[1].model_copy(update={"p_correct_calibrated": 0.45}),
    ]
    dec_abstain = policy.select(low_conf, ok_hw, default_candidate_catalog())
    assert dec_abstain.abstained is True
    assert dec_abstain.abstention_reason == "low_confidence"

    # Exact tie-break selects lexicographically deterministic winner
    tie_preds = [
        CandidatePrediction(
            model_id="model_b",
            p_correct_raw=0.8,
            p_correct_calibrated=0.8,
            pred_log_latency=6.0,
            pred_latency_ms=400.0,
            pred_memory_mb=800.0,
        ),
        CandidatePrediction(
            model_id="model_a",
            p_correct_raw=0.8,
            p_correct_calibrated=0.8,
            pred_log_latency=6.0,
            pred_latency_ms=400.0,
            pred_memory_mb=800.0,
        ),
    ]
    dec_tie = policy.select(tie_preds, ok_hw)
    assert dec_tie.selected_model == "model_a"


def test_end_to_end_synthetic_train_export_and_standalone_predict(tmp_path: Path) -> None:
    prompts = [f"Compute {i} + {i}" for i in range(12)] + [
        f"def fn_{i}(x): return x + {i}" for i in range(12)
    ]
    emb = TfidfSvdEmbeddingProvider(n_components=4).fit(prompts)
    emb_vecs = emb.embed_texts(prompts, use_cache=False).vectors

    cat = default_candidate_catalog()
    schema = FeatureSchema.build(emb.model_id, emb.model_version, emb.embedding_dim)
    prep = FeaturePreprocessor(schema)

    def make_split(split: str, n_start: int, n_end: int) -> PairedObservationDataset:
        s_ids, m_ids, ps, hws, cs = [], [], [], [], []
        yq, mq, ye, me, yc, yll, ylm, ml, ym, mm = [], [], [], [], [], [], [], [], [], []
        for idx in range(n_start, n_end):
            for m in ("qwen2.5:0.5b", "qwen2.5:1.5b"):
                s_ids.append(f"q_{idx}")
                m_ids.append(m)
                ps.append(prompts[idx])
                hws.append(HardwareContext(available_ram_mb=7000.0, total_ram_mb=16000.0))
                cs.append(cat[m])
                corr = 1.0 if (idx < 12 or m == "qwen2.5:1.5b") else 0.0
                yq.append(corr)
                mq.append(True)
                ye.append(corr)
                me.append(True)
                yc.append(1.0)
                lat = 350.0 if m == "qwen2.5:0.5b" else 650.0
                ylm.append(lat)
                yll.append(math.log1p(lat))
                ml.append(True)
                ym.append(850.0 if m == "qwen2.5:0.5b" else 1550.0)
                mm.append(True)
        return PairedObservationDataset(
            split_name=split,
            sample_ids=s_ids,
            model_ids=m_ids,
            prompts=ps,
            hardware_contexts=hws,
            candidates=cs,
            y_quality=np.array(yq, dtype=np.float32),
            quality_mask=np.array(mq, dtype=bool),
            y_end_to_end_success=np.array(ye, dtype=np.float32),
            end_to_end_mask=np.array(me, dtype=bool),
            y_completed=np.array(yc, dtype=np.float32),
            y_log_latency=np.array(yll, dtype=np.float32),
            y_latency_ms=np.array(ylm, dtype=np.float32),
            latency_mask=np.array(ml, dtype=bool),
            y_memory_mb=np.array(ym, dtype=np.float32),
            memory_mask=np.array(mm, dtype=bool),
            summary={"split": split},
        )

    tr_ds = make_split("train", 0, 18)
    va_ds = make_split("validation", 18, 24)

    tr_emb = emb.embed_texts(tr_ds.prompts, use_cache=False).vectors
    va_emb = emb.embed_texts(va_ds.prompts, use_cache=False).vectors
    X_tr = prep.fit_transform(
        prep.build_raw_matrix(tr_ds.prompts, tr_emb, tr_ds.hardware_contexts, tr_ds.candidates)
    ).X
    X_va = prep.transform(
        prep.build_raw_matrix(va_ds.prompts, va_emb, va_ds.hardware_contexts, va_ds.candidates)
    ).X

    res = train_multitask_router(
        X_tr,
        tr_ds,
        X_va,
        va_ds,
        TrainingConfig(seed=42, max_epochs=8, early_stopping_patience=4, batch_size=8),
    )
    assert res["epochs_trained"] >= 1
    assert res["param_counts"]["trainable_parameters"] > 0

    scaler = TemperatureScaler().fit(res["val_predictions"]["q_logits"], va_ds.y_end_to_end_success)
    export_dir = tmp_path / "exported_router"
    meta = export_router_bundle(
        export_dir=export_dir,
        model=res["model"],
        preprocessor=prep,
        embedding_provider=emb,
        scaler=scaler,
        policy_config=RoutingPolicyConfig(allow_fallback_below_confidence=True),
        candidate_catalog=cat,
        training_metadata={"synthetic_test": True},
        dataset_version="test_v1",
        export_onnx=False,
    )
    assert "router_weights.npz" in meta["artifact_checksums_sha256"]

    predictor = RouterPredictor.load(export_dir, embedding_cache_path=tmp_path / "pred_cache.sqlite")
    decision = predictor.predict(
        query="Extract invoice number INV-123 from this sentence.",
        hardware_state=HardwareContext(available_ram_mb=7000.0, total_ram_mb=16000.0),
        candidates=["qwen2.5:0.5b", "qwen2.5:1.5b"],
    )
    assert decision.abstained is False
    assert decision.selected_model in ("qwen2.5:0.5b", "qwen2.5:1.5b")
    assert decision.routing_overhead_ms is not None

    # Classical baselines also fit cleanly
    lr = SklearnCorrectnessRouter("logistic_regression").fit(X_tr, tr_ds.y_end_to_end_success)
    tree = SklearnCorrectnessRouter("hist_gbdt").fit(X_tr, tr_ds.y_end_to_end_success)
    assert lr.predict_probs_matrix(X_va).shape == (len(va_ds.prompts),)
    assert tree.predict_probs_matrix(X_va).shape == (len(va_ds.prompts),)
    assert AlwaysModelPredictor("qwen2.5:1.5b").name == "always_qwen2.5:1.5b"
    assert len(RandomPredictor(42).predict_candidates(prompts[:2], emb_vecs[:2], va_ds.hardware_contexts[:2], cat, ["qwen2.5:0.5b", "qwen2.5:1.5b"])) == 2
    assert len(QueryLengthHeuristicPredictor().predict_candidates(prompts[:2], emb_vecs[:2], va_ds.hardware_contexts[:2], cat, ["qwen2.5:0.5b", "qwen2.5:1.5b"])) == 2
    assert len(ResourceAwareHeuristicPredictor().predict_candidates(prompts[:2], emb_vecs[:2], va_ds.hardware_contexts[:2], cat, ["qwen2.5:0.5b", "qwen2.5:1.5b"])) == 2


def test_failure_taxonomy_separation() -> None:
    from backend.evaluation.taxonomy import classify_failure_mode, summarize_failure_taxonomy
    from benchmarks.reporting import BenchmarkRecord

    def mk_rec(**kwargs) -> BenchmarkRecord:
        base = dict(
            experiment_id="exp_tax",
            timestamp_utc="2026-12-09T00:00:00Z",
            model="qwen2.5:0.5b",
            runtime="ollama",
            execution_mode="warm",
            repetition=1,
            item_id="i1",
            category="arithmetic",
            difficulty="easy",
            dataset_version="v2",
            evaluation_method="numeric",
            prompt_chars=20,
            inference_success=True,
            end_to_end_latency_ms=100.0,
            evaluation_status="incorrect",
            response_text="42",
            extracted_answer=42.0,
            reference_answer=10.0,
        )
        base.update(kwargs)
        return BenchmarkRecord(**base)

    assert classify_failure_mode(mk_rec(evaluation_status="correct")) == "correct"
    assert classify_failure_mode(mk_rec(done_reason="length")) == "truncated_output"
    assert classify_failure_mode(mk_rec(extracted_answer=None, evaluation_reason="Could not extract a numeric value")) == "answer_format_or_instruction_failure"
    assert classify_failure_mode(mk_rec(inference_success=False, error_type="InferenceTimeoutError")) == "timeout_failure"
    assert classify_failure_mode(mk_rec(inference_success=False, error_type="InferenceCancelledError")) == "resource_failure"
    assert classify_failure_mode(mk_rec()) == "semantic_error"

    summ = summarize_failure_taxonomy([mk_rec(evaluation_status="correct"), mk_rec(item_id="i2", done_reason="length")])
    assert summ["qwen2.5:0.5b"]["mode_counts"]["correct"] == 1
    assert summ["qwen2.5:0.5b"]["mode_counts"]["truncated_output"] == 1


def test_head_eval_missing_telemetry_and_mcnemar() -> None:
    from training.evaluate import evaluate_head_predictions, paired_mcnemar_comparison

    cat = default_candidate_catalog()
    ds = PairedObservationDataset(
        split_name="validation",
        sample_ids=["s1", "s2", "s3"],
        model_ids=["qwen2.5:0.5b", "qwen2.5:0.5b", "qwen2.5:0.5b"],
        prompts=["p1", "p2", "p3"],
        hardware_contexts=[HardwareContext(available_ram_mb=7000.0, total_ram_mb=16000.0)] * 3,
        candidates=[cat["qwen2.5:0.5b"]] * 3,
        y_quality=np.array([1.0, 0.0, float("nan")], dtype=np.float32),
        quality_mask=np.array([True, True, False], dtype=bool),
        y_end_to_end_success=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        end_to_end_mask=np.array([True, True, True], dtype=bool),
        y_completed=np.array([1.0, 1.0, 0.0], dtype=np.float32),
        y_log_latency=np.array([math.log1p(200.0), float("nan"), float("nan")], dtype=np.float32),
        y_latency_ms=np.array([200.0, float("nan"), float("nan")], dtype=np.float32),
        latency_mask=np.array([True, False, False], dtype=bool),
        y_memory_mb=np.array([800.0, float("nan"), 900.0], dtype=np.float32),
        memory_mask=np.array([True, False, True], dtype=bool),
        summary={"split": "validation"},
    )
    res = evaluate_head_predictions(
        ds,
        q_logits=np.array([2.0, -2.0, -1.0]),
        pred_log_lat=np.array([math.log1p(250.0), 6.0, 6.0]),
        pred_mem_mb=np.array([750.0, 800.0, 950.0]),
    )
    assert res["quality_head"]["n_valid"] == 3
    assert res["latency_head"]["n_valid"] == 1
    assert res["latency_head"]["censored_or_missing"] == 2
    assert res["memory_head"]["n_valid"] == 2
    assert res["memory_head"]["missing"] == 1

    mc = paired_mcnemar_comparison(
        {"a": True, "b": True, "c": False, "d": True},
        {"a": True, "b": False, "c": True, "d": False},
    )
    assert mc["n_paired"] == 4
    assert mc["only_strategy_correct"] == 2
    assert mc["only_baseline_correct"] == 1
    assert 0.0 <= mc["exact_mcnemar_p_value"] <= 1.0
