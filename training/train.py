"""End-to-end Phase 3 training, validation, freezing, ablation, and held-out evaluation CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from backend.datasets.schema import load_dataset_samples
from backend.embeddings.cache import PersistentEmbeddingCache
from backend.embeddings.provider import (
    BaseEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    TfidfSvdEmbeddingProvider,
)
from backend.evaluation.labels import build_model_performance_labels
from backend.features.extractor import (
    CandidateModelMetadata,
    compute_candidate_training_priors,
    default_candidate_catalog,
)
from backend.features.preprocessing import FeaturePreprocessor
from backend.features.schema import FeatureGroup, FeatureSchema
from backend.monitoring.resource_guard import ResourceSafetyPolicy
from backend.routing.baselines import (
    AlwaysModelPredictor,
    QueryLengthHeuristicPredictor,
    RandomPredictor,
    ResourceAwareHeuristicPredictor,
    SklearnCorrectnessRouter,
)
from backend.routing.calibration import TemperatureScaler, sigmoid_array
from backend.routing.neural_router import NumpyMultiTaskMLP
from backend.routing.policy import CandidatePrediction, RoutingPolicyConfig
from backend.routing.predictor import RouterPredictor
from training.dataset import (
    PairedObservationDataset,
    assemble_split_dataset,
    load_compatible_records,
)
from training.evaluate import (
    evaluate_head_predictions,
    evaluate_routing_strategy,
    group_dataset_by_query,
    paired_mcnemar_comparison,
)
from training.export import export_router_bundle
from training.losses import MultiTaskLossWeights
from training.trainer import TrainingConfig, train_multitask_router
from training.visualize import generate_phase3_plots

logger = logging.getLogger(__name__)

CANDIDATE_MODELS = ["qwen2.5:0.5b", "qwen2.5:1.5b"]


def _embed_unique_prompts(
    provider: BaseEmbeddingProvider,
    prompts: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    unique_prompts = list(dict.fromkeys(prompts))
    batch = provider.embed_texts(unique_prompts, use_cache=True)
    prompt_to_vec = {p: batch.vectors[i] for i, p in enumerate(unique_prompts)}
    aligned = np.vstack([prompt_to_vec[p] for p in prompts]).astype(np.float32)
    stats = {
        "model_id": batch.model_id,
        "model_version": batch.model_version,
        "embedding_dim": batch.embedding_dim,
        "unique_prompts": len(unique_prompts),
        "cache_hits": batch.cache_hits,
        "cache_misses": batch.cache_misses,
        "load_duration_ms": batch.load_duration_ms,
        "embed_duration_ms": batch.embed_duration_ms,
        "process_rss_delta_mb": batch.process_rss_delta_mb,
    }
    return aligned, stats


def _make_embedder(
    backend: str,
    train_prompts: Sequence[str],
    cache_path: Path,
) -> BaseEmbeddingProvider:
    cache = PersistentEmbeddingCache(cache_path)
    if backend == "minilm":
        return SentenceTransformerEmbeddingProvider(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache=cache,
        )
    if backend == "tfidf_svd":
        prov = TfidfSvdEmbeddingProvider(n_components=64, cache=cache)
        prov.fit(list(dict.fromkeys(train_prompts)))
        return prov
    raise ValueError(f"Unsupported embedding backend: {backend}")


def _build_split_matrices(
    ds: PairedObservationDataset,
    embeddings: np.ndarray,
    active_groups: Sequence[FeatureGroup],
    embedder: BaseEmbeddingProvider,
    fitted_preprocessor: Optional[FeaturePreprocessor] = None,
) -> tuple[FeaturePreprocessor, np.ndarray]:
    if fitted_preprocessor is None:
        schema = FeatureSchema.build(
            embedding_model_id=embedder.model_id,
            embedding_model_version=embedder.model_version,
            embedding_dim=embedder.embedding_dim,
            active_groups=active_groups,
        )
        prep = FeaturePreprocessor(schema)
        X_raw = prep.build_raw_matrix(ds.prompts, embeddings, ds.hardware_contexts, ds.candidates)
        X_norm = prep.fit_transform(X_raw).X
        return prep, X_norm
    X_raw = fitted_preprocessor.build_raw_matrix(
        ds.prompts, embeddings, ds.hardware_contexts, ds.candidates
    )
    return fitted_preprocessor, fitted_preprocessor.transform(X_raw).X


def _build_grouped_neural_preds(
    ds: PairedObservationDataset,
    grouped: Sequence[dict[str, Any]],
    q_logits: np.ndarray,
    pred_log_lat: np.ndarray,
    pred_mem_mb: np.ndarray,
    scaler: Optional[TemperatureScaler],
) -> dict[int, list[CandidatePrediction]]:
    p_raw = sigmoid_array(q_logits)
    p_cal = scaler.predict_proba(q_logits) if scaler is not None else p_raw
    out: dict[int, list[CandidatePrediction]] = {}
    for q_idx, q in enumerate(grouped):
        preds: list[CandidatePrediction] = []
        for r_idx in q["row_indices"]:
            log_l = float(np.clip(pred_log_lat[r_idx], 0.0, 14.0))
            preds.append(
                CandidatePrediction(
                    model_id=ds.model_ids[r_idx],
                    p_correct_raw=float(p_raw[r_idx]),
                    p_correct_calibrated=float(p_cal[r_idx]),
                    quality_logit=float(q_logits[r_idx]),
                    pred_log_latency=log_l,
                    pred_latency_ms=max(0.0, float(np.expm1(log_l))),
                    pred_memory_mb=max(0.0, float(pred_mem_mb[r_idx])),
                )
            )
        out[q_idx] = preds
    return out


def _evaluate_all_baselines_and_neural(
    ds: PairedObservationDataset,
    X_norm: np.ndarray,
    embeddings: np.ndarray,
    q_logits: np.ndarray,
    pred_log_lat: np.ndarray,
    pred_mem_mb: np.ndarray,
    scaler: TemperatureScaler,
    clf_lr: SklearnCorrectnessRouter,
    clf_tree: SklearnCorrectnessRouter,
    policy_cfg_abstain: RoutingPolicyConfig,
    policy_cfg_no_abstain: RoutingPolicyConfig,
    candidate_catalog: dict[str, CandidateModelMetadata],
    overhead_ms: Optional[float] = None,
) -> list[dict[str, Any]]:
    grouped = group_dataset_by_query(ds)
    prompts_q = [q["prompt"] for q in grouped]
    hw_q = [q["hardware_ctx"] for q in grouped]
    # Pick first row index per query for unique embedding
    first_indices = [q["row_indices"][0] for q in grouped]
    emb_q = embeddings[first_indices]

    results: list[dict[str, Any]] = []

    # Fixed/Heuristic baselines share no-abstention feasibility check (except if hardware infeasible)
    for predictor in [
        AlwaysModelPredictor("qwen2.5:0.5b"),
        AlwaysModelPredictor("qwen2.5:1.5b"),
        RandomPredictor(seed=42),
        QueryLengthHeuristicPredictor(char_threshold=160),
        ResourceAwareHeuristicPredictor(),
    ]:
        cand_preds = predictor.predict_candidates(
            prompts_q, emb_q, hw_q, candidate_catalog, CANDIDATE_MODELS
        )
        cfg = policy_cfg_no_abstain.model_copy(
            update={"mode": "quality_first", "min_confidence_threshold": 0.0}
        )
        results.append(
            evaluate_routing_strategy(
                predictor.name, grouped, cand_preds, cfg, candidate_catalog, overhead_ms=0.1
            )
        )

    # Classical learned baselines
    X_grouped = [X_norm[q["row_indices"]] for q in grouped]
    cand_order_grouped = [[ds.model_ids[idx] for idx in q["row_indices"]] for q in grouped]
    for clf in [clf_lr, clf_tree]:
        out_preds: dict[int, list[CandidatePrediction]] = {}
        for q_idx, X_q in enumerate(X_grouped):
            probs = clf.predict_probs_matrix(X_q)
            preds: list[CandidatePrediction] = []
            for j, mid in enumerate(cand_order_grouped[q_idx]):
                meta = candidate_catalog[mid]
                lat = max(1.0, float(meta.hist_mean_latency_ms))
                preds.append(
                    CandidatePrediction(
                        model_id=mid,
                        p_correct_raw=float(probs[j]),
                        p_correct_calibrated=float(probs[j]),
                        pred_log_latency=float(np.log1p(lat)),
                        pred_latency_ms=lat,
                        pred_memory_mb=float(meta.hist_mean_private_mb),
                    )
                )
            out_preds[q_idx] = preds
        results.append(
            evaluate_routing_strategy(
                f"{clf.name}_no_abstain",
                grouped,
                out_preds,
                policy_cfg_no_abstain,
                candidate_catalog,
                overhead_ms=0.5,
            )
        )

    # Multi-task neural router across policy modes + abstention/no-abstention
    neural_preds = _build_grouped_neural_preds(
        ds, grouped, q_logits, pred_log_lat, pred_mem_mb, scaler
    )
    results.append(
        evaluate_routing_strategy(
            "neural_router_balanced_no_abstain",
            grouped,
            neural_preds,
            policy_cfg_no_abstain,
            candidate_catalog,
            overhead_ms=overhead_ms,
        )
    )
    results.append(
        evaluate_routing_strategy(
            "neural_router_balanced_abstain",
            grouped,
            neural_preds,
            policy_cfg_abstain,
            candidate_catalog,
            overhead_ms=overhead_ms,
        )
    )
    for mode_name in ("quality_first", "latency_first", "memory_first"):
        m_cfg = policy_cfg_no_abstain.model_copy(update={"mode": mode_name})
        results.append(
            evaluate_routing_strategy(
                f"neural_router_{mode_name}",
                grouped,
                neural_preds,
                m_cfg,
                candidate_catalog,
                overhead_ms=overhead_ms,
            )
        )

    # Offline oracle upper bound (using observed ground-truth outcomes!)
    oracle_preds: dict[int, list[CandidatePrediction]] = {}
    for q_idx, q in enumerate(grouped):
        gt = q["ground_truth"]
        preds = []
        for mid in CANDIDATE_MODELS:
            obs = gt.get(mid) or {}
            corr = 1.0 if obs.get("end_to_end_correct") else 0.0
            lat = obs.get("latency_ms") or 1e5
            mem = obs.get("memory_mb") or 2000.0
            preds.append(
                CandidatePrediction(
                    model_id=mid,
                    p_correct_raw=corr,
                    p_correct_calibrated=corr,
                    pred_log_latency=float(np.log1p(lat)),
                    pred_latency_ms=float(lat),
                    pred_memory_mb=float(mem),
                )
            )
        oracle_preds[q_idx] = preds
    oracle_cfg = policy_cfg_abstain.model_copy(
        update={
            "mode": "balanced",
            "min_confidence_threshold": 0.5,
            "latency_penalty_weight": 0.05,
            "memory_penalty_weight": 0.01,
        }
    )
    oracle_res = evaluate_routing_strategy(
        "offline_oracle_upper_bound", grouped, oracle_preds, oracle_cfg, candidate_catalog
    )
    oracle_res["is_oracle_reference"] = True
    results.append(oracle_res)

    # Compute paired McNemar vs Always 1.5B
    base_15 = next((r for r in results if r["strategy"] == "always_qwen2.5:1.5b"), None)
    if base_15 is not None:
        base_out = base_15["per_query_outcomes"]
        for r in results:
            if r["strategy"] == "always_qwen2.5:1.5b":
                continue
            r["paired_vs_always_1.5b"] = paired_mcnemar_comparison(
                r["per_query_outcomes"], base_out
            )

    # Strip raw per-query map before JSON dump while keeping concise summary
    cleaned: list[dict[str, Any]] = []
    for r in results:
        copy_r = {k: v for k, v in r.items() if k != "per_query_outcomes"}
        cleaned.append(copy_r)
    return cleaned


def run_train_val(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = Path(args.export_dir)

    train_samples = load_dataset_samples(args.train_dataset)
    val_samples = load_dataset_samples(args.val_dataset)

    raw_recs, cfgs = load_compatible_records(args.experiments, CANDIDATE_MODELS)
    all_samples_map = {s.sample_id: s for s in [*train_samples, *val_samples]}
    labels = build_model_performance_labels(raw_recs, cfgs, all_samples_map)

    train_labels_only = [l for l in labels if l.split == "train"]
    val_labels_only = [l for l in labels if l.split == "validation"]

    candidate_catalog = compute_candidate_training_priors(
        train_labels_only, default_candidate_catalog()
    )

    train_ds = assemble_split_dataset(
        "train", train_samples, train_labels_only, CANDIDATE_MODELS, candidate_catalog, cfgs
    )
    val_ds = assemble_split_dataset(
        "validation", val_samples, val_labels_only, CANDIDATE_MODELS, candidate_catalog, cfgs
    )

    logger.info("Train dataset: %s", train_ds.summary)
    logger.info("Validation dataset: %s", val_ds.summary)

    cache_path = Path("data/embedding_cache.sqlite")
    embedder = _make_embedder(args.embedding_backend, train_ds.prompts, cache_path)
    tr_emb, tr_emb_stats = _embed_unique_prompts(embedder, train_ds.prompts)
    va_emb, va_emb_stats = _embed_unique_prompts(embedder, val_ds.prompts)
    # Unload embedding weights so router memory footprint stays minimal
    embedder.unload()

    # Build full feature matrices (fit normalization strictly on train!)
    prep, X_train = _build_split_matrices(
        train_ds, tr_emb, ("lexical", "semantic", "hardware", "candidate"), embedder, None
    )
    _, X_val = _build_split_matrices(
        val_ds, va_emb, ("lexical", "semantic", "hardware", "candidate"), embedder, prep
    )

    # Compute training-derived latency & memory normalization bounds for policy
    valid_logs = train_ds.y_log_latency[train_ds.latency_mask]
    valid_mems = train_ds.y_memory_mb[train_ds.memory_mask]
    log_lat_min = float(np.min(valid_logs)) if valid_logs.size else 5.0
    log_lat_max = float(np.max(valid_logs)) if valid_logs.size else 10.5
    mem_min = float(np.min(valid_mems)) if valid_mems.size else 400.0
    mem_max = float(np.max(valid_mems)) if valid_mems.size else 2000.0

    # Bounded hyperparameter comparison on train/validation
    hparam_grid = [
        {"name": "compact_64_32_d0.1", "proj_dim": 64, "hidden1": 64, "hidden2": 32, "dropout": 0.1, "lr": 1e-3, "wd": 1e-3},
        {"name": "wide_96_48_d0.15", "proj_dim": 96, "hidden1": 96, "hidden2": 48, "dropout": 0.15, "lr": 1e-3, "wd": 2e-3},
        {"name": "reg_48_24_d0.2", "proj_dim": 48, "hidden1": 48, "hidden2": 24, "dropout": 0.2, "lr": 5e-4, "wd": 5e-3},
        {"name": "shallow_64_lr1e3", "proj_dim": 64, "hidden1": 64, "hidden2": 32, "dropout": 0.1, "lr": 1e-3, "wd": 1e-3, "use_fc2": False},
    ]

    hparam_runs: list[dict[str, Any]] = []
    best_run: Optional[dict[str, Any]] = None
    best_cfg_spec: Optional[dict[str, Any]] = None
    best_val_score = -1.0

    for spec in hparam_grid:
        cfg = TrainingConfig(
            seed=args.seed,
            learning_rate=spec["lr"],
            weight_decay=spec["wd"],
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            early_stopping_patience=15,
            proj_dim=spec["proj_dim"],
            hidden1=spec["hidden1"],
            hidden2=spec["hidden2"],
            dropout=spec["dropout"],
            activation="gelu",
            use_layernorm=True,
            use_fc2=spec.get("use_fc2", True),
            loss_weights=MultiTaskLossWeights(quality=1.0, latency=0.5, memory=0.5),
        )
        res = train_multitask_router(X_train, train_ds, X_val, val_ds, cfg)
        val_auc = res["val_predictions"]["roc_auc"] or 0.5
        val_loss = res["best_val_loss"]
        hparam_runs.append(
            {
                "name": spec["name"],
                "param_counts": res["param_counts"],
                "best_epoch": res["best_epoch"],
                "best_val_loss": val_loss,
                "val_quality_loss": res["val_predictions"]["loss_quality"],
                "val_latency_loss": res["val_predictions"]["loss_latency"],
                "val_memory_loss": res["val_predictions"]["loss_memory"],
                "val_roc_auc": val_auc,
                "val_accuracy": res["val_predictions"]["accuracy"],
            }
        )
        # Model selection favors higher validation ROC-AUC & lower validation loss
        composite = float(val_auc) - 0.15 * float(val_loss)
        if composite > best_val_score:
            best_val_score = composite
            best_run = res
            best_cfg_spec = spec

    assert best_run is not None and best_cfg_spec is not None

    # Multi-seed stability check on winning architecture
    seed_stability: list[dict[str, Any]] = []
    for s in [42, 7, 2026]:
        s_cfg = TrainingConfig(
            seed=s,
            learning_rate=best_cfg_spec["lr"],
            weight_decay=best_cfg_spec["wd"],
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            early_stopping_patience=15,
            proj_dim=best_cfg_spec["proj_dim"],
            hidden1=best_cfg_spec["hidden1"],
            hidden2=best_cfg_spec["hidden2"],
            dropout=best_cfg_spec["dropout"],
            activation="gelu",
            use_layernorm=True,
            use_fc2=best_cfg_spec.get("use_fc2", True),
            loss_weights=MultiTaskLossWeights(quality=1.0, latency=0.5, memory=0.5),
        )
        sr = train_multitask_router(X_train, train_ds, X_val, val_ds, s_cfg)
        seed_stability.append(
            {
                "seed": s,
                "best_epoch": sr["best_epoch"],
                "best_val_loss": sr["best_val_loss"],
                "val_accuracy": sr["val_predictions"]["accuracy"],
                "val_roc_auc": sr["val_predictions"]["roc_auc"],
            }
        )

    # Fit temperature scaling calibration strictly on validation logits
    val_qm = np.asarray(val_ds.end_to_end_mask, dtype=bool)
    scaler = TemperatureScaler().fit(
        best_run["val_predictions"]["q_logits"][val_qm],
        val_ds.y_end_to_end_success[val_qm],
    )

    val_head_eval = evaluate_head_predictions(
        val_ds,
        best_run["val_predictions"]["q_logits"],
        best_run["val_predictions"]["pred_log_latency"],
        best_run["val_predictions"]["pred_memory_mb"],
        scaler=scaler,
    )

    # Train classical baselines strictly on X_train
    tr_qm = np.asarray(train_ds.end_to_end_mask, dtype=bool)
    clf_lr = SklearnCorrectnessRouter("logistic_regression", random_state=args.seed).fit(
        X_train[tr_qm], train_ds.y_end_to_end_success[tr_qm]
    )
    clf_tree = SklearnCorrectnessRouter("hist_gbdt", random_state=args.seed).fit(
        X_train[tr_qm], train_ds.y_end_to_end_success[tr_qm]
    )

    policy_abstain = RoutingPolicyConfig(
        mode="balanced",
        min_confidence_threshold=args.confidence_threshold,
        latency_penalty_weight=0.15,
        memory_penalty_weight=0.05,
        log_latency_min=log_lat_min,
        log_latency_max=log_lat_max,
        memory_min_mb=mem_min,
        memory_max_mb=mem_max,
        allow_fallback_below_confidence=False,
        safety_policy=ResourceSafetyPolicy(),
    )
    policy_no_abstain = policy_abstain.model_copy(
        update={"allow_fallback_below_confidence": True}
    )

    # Export bundle first so we can measure real standalone RouterPredictor overhead!
    training_meta = {
        "selected_hparam_config": best_cfg_spec,
        "best_epoch": best_run["best_epoch"],
        "best_val_loss": best_run["best_val_loss"],
        "seed": args.seed,
        "train_summary": train_ds.summary,
        "val_summary": val_ds.summary,
        "embedding_stats_train": tr_emb_stats,
        "embedding_stats_val": va_emb_stats,
        "seed_stability": seed_stability,
    }
    export_meta = export_router_bundle(
        export_dir=export_dir,
        model=best_run["model"],
        preprocessor=prep,
        embedding_provider=embedder,
        scaler=scaler,
        policy_config=policy_no_abstain,
        candidate_catalog=candidate_catalog,
        training_metadata=training_meta,
        dataset_version="routemind_v2.0.0",
        export_onnx=True,
    )

    # Measure real standalone predictor latency overhead on 30 cached + 10 uncached prompts
    standalone = RouterPredictor.load(export_dir, embedding_cache_path=cache_path)
    val_grouped = group_dataset_by_query(val_ds)
    overheads_cached: list[float] = []
    for q in val_grouped[:30]:
        dec = standalone.predict(q["prompt"], q["hardware_ctx"], CANDIDATE_MODELS, use_embedding_cache=True)
        if dec.routing_overhead_ms is not None:
            overheads_cached.append(dec.routing_overhead_ms)
    overheads_uncached: list[float] = []
    for q in val_grouped[:10]:
        dec_u = standalone.predict(q["prompt"], q["hardware_ctx"], CANDIDATE_MODELS, use_embedding_cache=False)
        if dec_u.routing_overhead_ms is not None:
            overheads_uncached.append(dec_u.routing_overhead_ms)
    standalone.embedding_provider.unload()
    mean_overhead_ms = float(np.mean(overheads_cached)) if overheads_cached else None
    mean_overhead_uncached_ms = float(np.mean(overheads_uncached)) if overheads_uncached else None

    val_strategies = _evaluate_all_baselines_and_neural(
        ds=val_ds,
        X_norm=X_val,
        embeddings=va_emb,
        q_logits=best_run["val_predictions"]["q_logits"],
        pred_log_lat=best_run["val_predictions"]["pred_log_latency"],
        pred_mem_mb=best_run["val_predictions"]["pred_memory_mb"],
        scaler=scaler,
        clf_lr=clf_lr,
        clf_tree=clf_tree,
        policy_cfg_abstain=policy_abstain,
        policy_cfg_no_abstain=policy_no_abstain,
        candidate_catalog=candidate_catalog,
        overhead_ms=mean_overhead_ms,
    )

    # Bounded Ablation Studies (Task O) on exact same splits
    ablation_specs: list[tuple[str, tuple[FeatureGroup, ...], MultiTaskLossWeights]] = [
        ("lexical_only_plus_cand", ("lexical", "candidate"), MultiTaskLossWeights(1.0, 0.5, 0.5)),
        ("semantic_only_plus_cand", ("semantic", "candidate"), MultiTaskLossWeights(1.0, 0.5, 0.5)),
        ("lexical_semantic_cand", ("lexical", "semantic", "candidate"), MultiTaskLossWeights(1.0, 0.5, 0.5)),
        ("single_task_quality_only", ("lexical", "semantic", "hardware", "candidate"), MultiTaskLossWeights(1.0, 0.0, 0.0)),
        ("all_features_multitask", ("lexical", "semantic", "hardware", "candidate"), MultiTaskLossWeights(1.0, 0.5, 0.5)),
    ]
    ablation_results: list[dict[str, Any]] = []
    for ab_name, groups, lw in ablation_specs:
        ab_prep, ab_Xtr = _build_split_matrices(train_ds, tr_emb, groups, embedder, None)
        _, ab_Xva = _build_split_matrices(val_ds, va_emb, groups, embedder, ab_prep)
        ab_cfg = TrainingConfig(
            seed=args.seed,
            learning_rate=best_cfg_spec["lr"],
            weight_decay=best_cfg_spec["wd"],
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            early_stopping_patience=15,
            proj_dim=best_cfg_spec["proj_dim"],
            hidden1=best_cfg_spec["hidden1"],
            hidden2=best_cfg_spec["hidden2"],
            dropout=best_cfg_spec["dropout"],
            activation="gelu",
            use_layernorm=True,
            use_fc2=best_cfg_spec.get("use_fc2", True),
            loss_weights=lw,
        )
        ab_res = train_multitask_router(ab_Xtr, train_ds, ab_Xva, val_ds, ab_cfg)
        ab_scaler = TemperatureScaler().fit(
            ab_res["val_predictions"]["q_logits"][val_qm],
            val_ds.y_end_to_end_success[val_qm],
        )
        ab_heads = evaluate_head_predictions(
            val_ds,
            ab_res["val_predictions"]["q_logits"],
            ab_res["val_predictions"]["pred_log_latency"],
            ab_res["val_predictions"]["pred_memory_mb"],
            scaler=ab_scaler,
        )
        ab_grouped_preds = _build_grouped_neural_preds(
            val_ds,
            val_grouped,
            ab_res["val_predictions"]["q_logits"],
            ab_res["val_predictions"]["pred_log_latency"],
            ab_res["val_predictions"]["pred_memory_mb"],
            ab_scaler,
        )
        ab_route = evaluate_routing_strategy(
            ab_name, val_grouped, ab_grouped_preds, policy_no_abstain, candidate_catalog
        )
        ablation_results.append(
            {
                "ablation": ab_name,
                "active_groups": list(groups),
                "loss_weights": asdict(lw),
                "input_dim": int(ab_Xtr.shape[1]),
                "params": ab_res["param_counts"]["trainable_parameters"],
                "roc_auc": ab_heads["quality_head"]["roc_auc"],
                "ece": ab_heads["quality_head"]["calibration_calibrated"]["ece"],
                "latency_mae_ms": ab_heads["latency_head"].get("mae_ms"),
                "memory_mae_mb": ab_heads["memory_head"].get("mae_mb"),
                "e2e_accuracy_no_abstain": ab_route["end_to_end_accuracy"],
                "mean_selected_latency_ms": ab_route["mean_selected_latency_ms"],
                "mean_selected_memory_mb": ab_route["mean_selected_memory_mb"],
                "model_selections": ab_route["model_selections"],
            }
        )

    if args.embedding_backend == "minilm":
        tfidf_emb = _make_embedder("tfidf_svd", train_ds.prompts, cache_path)
        tfidf_tr, _ = _embed_unique_prompts(tfidf_emb, train_ds.prompts)
        tfidf_va, _ = _embed_unique_prompts(tfidf_emb, val_ds.prompts)
        tf_groups: tuple[FeatureGroup, ...] = ("lexical", "semantic", "hardware", "candidate")
        tf_prep, tf_Xtr = _build_split_matrices(train_ds, tfidf_tr, tf_groups, tfidf_emb, None)
        _, tf_Xva = _build_split_matrices(val_ds, tfidf_va, tf_groups, tfidf_emb, tf_prep)
        tf_cfg = TrainingConfig(
            seed=args.seed,
            learning_rate=best_cfg_spec["lr"],
            weight_decay=best_cfg_spec["wd"],
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            early_stopping_patience=15,
            proj_dim=best_cfg_spec["proj_dim"],
            hidden1=best_cfg_spec["hidden1"],
            hidden2=best_cfg_spec["hidden2"],
            dropout=best_cfg_spec["dropout"],
            activation="gelu",
            use_layernorm=True,
            use_fc2=best_cfg_spec.get("use_fc2", True),
            loss_weights=MultiTaskLossWeights(1.0, 0.5, 0.5),
        )
        tf_res = train_multitask_router(tf_Xtr, train_ds, tf_Xva, val_ds, tf_cfg)
        tf_scaler = TemperatureScaler().fit(
            tf_res["val_predictions"]["q_logits"][val_qm],
            val_ds.y_end_to_end_success[val_qm],
        )
        tf_heads = evaluate_head_predictions(
            val_ds,
            tf_res["val_predictions"]["q_logits"],
            tf_res["val_predictions"]["pred_log_latency"],
            tf_res["val_predictions"]["pred_memory_mb"],
            scaler=tf_scaler,
        )
        tf_preds = _build_grouped_neural_preds(
            val_ds,
            val_grouped,
            tf_res["val_predictions"]["q_logits"],
            tf_res["val_predictions"]["pred_log_latency"],
            tf_res["val_predictions"]["pred_memory_mb"],
            tf_scaler,
        )
        tf_route = evaluate_routing_strategy(
            "tfidf_svd_64_multitask", val_grouped, tf_preds, policy_no_abstain, candidate_catalog
        )
        ablation_results.append(
            {
                "ablation": "tfidf_svd_64_multitask",
                "active_groups": list(tf_groups),
                "loss_weights": asdict(MultiTaskLossWeights(1.0, 0.5, 0.5)),
                "input_dim": int(tf_Xtr.shape[1]),
                "params": tf_res["param_counts"]["trainable_parameters"],
                "roc_auc": tf_heads["quality_head"]["roc_auc"],
                "ece": tf_heads["quality_head"]["calibration_calibrated"]["ece"],
                "latency_mae_ms": tf_heads["latency_head"].get("mae_ms"),
                "memory_mae_mb": tf_heads["memory_head"].get("mae_mb"),
                "e2e_accuracy_no_abstain": tf_route["end_to_end_accuracy"],
                "mean_selected_latency_ms": tf_route["mean_selected_latency_ms"],
                "mean_selected_memory_mb": tf_route["mean_selected_memory_mb"],
                "model_selections": tf_route["model_selections"],
            }
        )

    plot_paths = generate_phase3_plots(
        output_dir=out_dir,
        split_label="validation",
        history=best_run["history"],
        head_eval=val_head_eval,
        strategy_results=val_strategies,
        ablation_results=ablation_results,
    )

    # Save frozen lockfile + classical baseline artifacts for un-retuned test evaluation
    frozen_lock = {
        "frozen_at_utc": export_meta["exported_at_utc"],
        "export_dir": str(export_dir),
        "metadata_sha256": hashlib.sha256((export_dir / "metadata.json").read_bytes()).hexdigest(),
        "weights_sha256": export_meta["artifact_checksums_sha256"]["router_weights.npz"],
        "confidence_threshold": args.confidence_threshold,
        "embedding_backend": args.embedding_backend,
        "seed": args.seed,
    }
    (export_dir / "frozen_eval_config.json").write_text(
        json.dumps(frozen_lock, indent=2), encoding="utf-8"
    )
    # Save classical sklearn baselines via joblib/pickle inside export_dir for identical held-out test run
    import pickle
    with (export_dir / "classical_baselines.pkl").open("wb") as fh:
        pickle.dump({"logistic_regression": clf_lr, "hist_gbdt": clf_tree}, fh)

    report = {
        "phase": "train_val_frozen",
        "train_summary": train_ds.summary,
        "validation_summary": val_ds.summary,
        "embedding_stats": {"train": tr_emb_stats, "validation": va_emb_stats},
        "hparam_comparison": hparam_runs,
        "selected_hparam": best_cfg_spec,
        "seed_stability": seed_stability,
        "calibration": scaler.to_dict(),
        "validation_head_metrics": {
            "quality_head": {k: v for k, v in val_head_eval["quality_head"].items() if k not in ("roc_curve", "pr_curve")},
            "latency_head": {k: v for k, v in val_head_eval["latency_head"].items() if k not in ("y_true_ms", "y_pred_ms")},
            "memory_head": {k: v for k, v in val_head_eval["memory_head"].items() if k not in ("y_true_mb", "y_pred_mb")},
        },
        "validation_strategies": val_strategies,
        "validation_ablations": ablation_results,
        "router_overhead_cached_ms": mean_overhead_ms,
        "router_overhead_uncached_ms": mean_overhead_uncached_ms,
        "router_overhead_samples": len(overheads_cached),
        "export_metadata": export_meta,
        "frozen_lock": frozen_lock,
        "plots": plot_paths,
    }
    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_eval_test(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate strictly frozen Phase 3 artifacts on isolated held-out test split."""
    export_dir = Path(args.export_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lock = json.loads((export_dir / "frozen_eval_config.json").read_text(encoding="utf-8"))
    actual_weights_hash = hashlib.sha256((export_dir / "router_weights.npz").read_bytes()).hexdigest()
    if actual_weights_hash != lock["weights_sha256"]:
        raise RuntimeError(
            "Frozen weight checksum mismatch! Refusing to run test evaluation on modified weights."
        )

    test_samples = load_dataset_samples(args.test_dataset)
    raw_recs, cfgs = load_compatible_records(args.test_experiments, CANDIDATE_MODELS)
    samples_map = {s.sample_id: s for s in test_samples}
    labels = [l for l in build_model_performance_labels(raw_recs, cfgs, samples_map) if l.split == "test"]

    cat_raw = json.loads((export_dir / "candidate_catalog.json").read_text(encoding="utf-8"))
    catalog = {k: CandidateModelMetadata.model_validate(v) for k, v in cat_raw.items()}

    test_ds = assemble_split_dataset(
        "test", test_samples, labels, CANDIDATE_MODELS, catalog, cfgs
    )

    cache_path = Path("data/embedding_cache.sqlite")
    standalone = RouterPredictor.load(export_dir, embedding_cache_path=cache_path)
    te_emb, te_emb_stats = _embed_unique_prompts(standalone.embedding_provider, test_ds.prompts)
    standalone.embedding_provider.unload()

    _, X_test = _build_split_matrices(
        test_ds, te_emb, standalone.preprocessor.schema.active_groups, standalone.embedding_provider, standalone.preprocessor
    )
    q_logits, pred_log_lat, pred_mem_mb = standalone.mlp.forward_batch(X_test)
    head_eval = evaluate_head_predictions(
        test_ds, q_logits, pred_log_lat, pred_mem_mb, scaler=standalone.mlp.scaler
    )

    import pickle
    with (export_dir / "classical_baselines.pkl").open("rb") as fh:
        classical = pickle.load(fh)

    policy_no_abstain = standalone.policy.config.model_copy(
        update={"allow_fallback_below_confidence": True}
    )
    policy_abstain = policy_no_abstain.model_copy(
        update={
            "allow_fallback_below_confidence": False,
            "min_confidence_threshold": float(lock["confidence_threshold"]),
        }
    )

    # Measure real overhead on first 30 test queries (uncached first pass vs cached)
    test_grouped = group_dataset_by_query(test_ds)
    overheads_ms: list[float] = []
    for q in test_grouped[:30]:
        dec = standalone.predict(q["prompt"], q["hardware_ctx"], CANDIDATE_MODELS, use_embedding_cache=True)
        if dec.routing_overhead_ms is not None:
            overheads_ms.append(dec.routing_overhead_ms)
    mean_overhead_ms = float(np.mean(overheads_ms)) if overheads_ms else None

    strategies = _evaluate_all_baselines_and_neural(
        ds=test_ds,
        X_norm=X_test,
        embeddings=te_emb,
        q_logits=q_logits,
        pred_log_lat=pred_log_lat,
        pred_mem_mb=pred_mem_mb,
        scaler=standalone.mlp.scaler,
        clf_lr=classical["logistic_regression"],
        clf_tree=classical["hist_gbdt"],
        policy_cfg_abstain=policy_abstain,
        policy_cfg_no_abstain=policy_no_abstain,
        candidate_catalog=catalog,
        overhead_ms=mean_overhead_ms,
    )

    plot_paths = generate_phase3_plots(
        output_dir=out_dir,
        split_label="test",
        history=[],
        head_eval=head_eval,
        strategy_results=strategies,
        ablation_results=[],
    )

    report = {
        "phase": "frozen_held_out_test",
        "frozen_lock": lock,
        "test_summary": test_ds.summary,
        "embedding_stats": te_emb_stats,
        "test_head_metrics": {
            "quality_head": {k: v for k, v in head_eval["quality_head"].items() if k not in ("roc_curve", "pr_curve")},
            "latency_head": {k: v for k, v in head_eval["latency_head"].items() if k not in ("y_true_ms", "y_pred_ms")},
            "memory_head": {k: v for k, v in head_eval["memory_head"].items() if k not in ("y_true_mb", "y_pred_mb")},
        },
        "test_strategies": strategies,
        "router_overhead_cached_ms": mean_overhead_ms,
        "plots": plot_paths,
    }
    (out_dir / "test_evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m training.train")
    parser.add_argument("--phase", choices=["train_val", "eval_test"], required=True)
    parser.add_argument("--train-dataset", type=Path, default=Path("datasets/processed/train.jsonl"))
    parser.add_argument("--val-dataset", type=Path, default=Path("datasets/processed/validation.jsonl"))
    parser.add_argument("--test-dataset", type=Path, default=Path("datasets/processed/test.jsonl"))
    parser.add_argument("--experiments", nargs="+", type=Path, default=[])
    parser.add_argument("--test-experiments", nargs="+", type=Path, default=[])
    parser.add_argument("--embedding-backend", choices=["minilm", "tfidf_svd"], default="minilm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--confidence-threshold", type=float, default=0.45)
    parser.add_argument("--export-dir", type=Path, default=Path("models/router/v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/router_phase3"))
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    if args.phase == "train_val":
        if not args.experiments:
            parser.error("--experiments is required for train_val")
        res = run_train_val(args)
        print(json.dumps({
            "phase": res["phase"],
            "selected_hparam": res["selected_hparam"],
            "val_roc_auc": res["validation_head_metrics"]["quality_head"]["roc_auc"],
            "val_ece_calibrated": res["validation_head_metrics"]["quality_head"]["calibration_calibrated"]["ece"],
            "export_dir": str(args.export_dir),
        }, indent=2))
    else:
        if not args.test_experiments:
            parser.error("--test-experiments is required for eval_test")
        res = run_eval_test(args)
        print(json.dumps({
            "phase": res["phase"],
            "test_roc_auc": res["test_head_metrics"]["quality_head"]["roc_auc"],
            "strategies_count": len(res["test_strategies"]),
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
