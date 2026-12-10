"""Task J: Embedding, lexical, and router architecture latency/memory/accuracy ablation study."""

from __future__ import annotations

import gc
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from backend.datasets.schema import load_dataset_samples
from backend.embeddings.cache import PersistentEmbeddingCache
from backend.embeddings.provider import (
    SentenceTransformerEmbeddingProvider,
    TfidfSvdEmbeddingProvider,
)
from backend.evaluation.labels import ModelPerformanceLabel
from backend.features.extractor import (
    compute_candidate_training_priors,
    default_candidate_catalog,
    extract_lexical_features,
)
from backend.features.preprocessing import FeaturePreprocessor
from backend.features.schema import FeatureSchema
from backend.monitoring.hardware_profiler import HardwareProfiler
from backend.monitoring.hardware_state import HardwareStateManager
from backend.routing.baselines import SklearnCorrectnessRouter
from backend.routing.calibration import TemperatureScaler
from backend.routing.predictor import RouterPredictor
from training.dataset import assemble_split_dataset
from training.evaluate import evaluate_head_predictions
from training.losses import MultiTaskLossWeights
from training.trainer import TrainingConfig, train_multitask_router

CANDIDATE_MODELS = ["qwen2.5:0.5b", "qwen2.5:1.5b"]


def _load_labels(path: Path) -> list[ModelPerformanceLabel]:
    return [ModelPerformanceLabel(**json.loads(ln)) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _pct95(vals: list[float]) -> float:
    s = sorted(vals)
    return float(s[min(len(s) - 1, int(0.95 * (len(s) - 1)))]) if s else 0.0


def run_ablation(output_path: Path = Path("results/phase7_embedding_ablation.json")) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())

    # 1. Measure Component Micro-Benchmarks
    sample_prompts = [
        f"Evaluate ({15 + i} * {7 + (i % 5)}) + {10 + i}. Output integer only."
        for i in range(25)
    ]

    # 1a. Cold & warm uncached MiniLM (zero-regex PyTorch fallback verified cos=1.0)
    with tempfile.TemporaryDirectory() as tmp:
        c_tmp = PersistentEmbeddingCache(Path(tmp) / "emb_bench.sqlite", memory_max_entries=128)
        minilm = SentenceTransformerEmbeddingProvider(cache=c_tmp)
        rss_before = proc.memory_info().rss / (1024.0 * 1024.0)
        b0 = minilm.embed_texts([sample_prompts[0]], use_cache=False)
        cold_minilm_load_ms = float(b0.load_duration_ms or b0.embed_duration_ms)
        rss_after = proc.memory_info().rss / (1024.0 * 1024.0)
        minilm_rss_delta_mb = max(0.0, rss_after - rss_before)

        uncached_lats: list[float] = []
        for q in sample_prompts[1:21]:
            res = minilm.embed_texts([q], use_cache=False)
            uncached_lats.append(float(res.embed_duration_ms))

        # Populate cache once, then benchmark Memory LRU vs Cold-Memory/Warm-SQLite lookup
        minilm.embed_texts(sample_prompts[:20], use_cache=True)
        mem_hit_lats: list[float] = []
        for q in sample_prompts[:20]:
            res = minilm.embed_texts([q], use_cache=True)
            mem_hit_lats.append(float(res.embed_duration_ms))

        # Force fresh cache instance with memory LRU disabled to measure pure SQLite read latency
        c_sqlite_only = PersistentEmbeddingCache(Path(tmp) / "emb_bench.sqlite", memory_max_entries=0)
        minilm_sql = SentenceTransformerEmbeddingProvider(cache=c_sqlite_only)
        sqlite_hit_lats: list[float] = []
        for q in sample_prompts[:20]:
            res = minilm_sql.embed_texts([q], use_cache=True)
            sqlite_hit_lats.append(float(res.embed_duration_ms))

        minilm.unload()
        gc.collect()

    # 1b. Measure HardwareStateManager refresh & Lexical extraction & NumPy router ranking
    profiler = HardwareProfiler(sample_interval_ms=100.0)
    hw_mgr = HardwareStateManager(profiler=profiler, engine=None, snapshot_ttl_s=2.0)
    hw_lats: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        hw_st = hw_mgr.get_state(force_refresh=True)
        hw_lats.append((time.perf_counter() - t0) * 1000.0)

    hw_ctx = hw_st.to_hardware_context()
    c_meta = default_candidate_catalog()["qwen2.5:0.5b"]
    lex_lats: list[float] = []
    for q in sample_prompts[:20]:
        t0 = time.perf_counter()
        _ = extract_lexical_features(q)
        lex_lats.append((time.perf_counter() - t0) * 1000.0)

    v1_pred = RouterPredictor.load(Path("models/router/v1"), embedding_cache_path=Path("data/embedding_cache.sqlite"))
    # Warm cache on 10 Phase 3 test queries to time cached MLP + policy scoring purely
    p3_test_prompts = [s.prompt for s in load_dataset_samples(Path("datasets/processed/test.jsonl"))[:15]]
    for q in p3_test_prompts:
        _ = v1_pred.predict(q, hw_ctx, CANDIDATE_MODELS, use_embedding_cache=True)
    cached_router_lats: list[float] = []
    for q in p3_test_prompts:
        t0 = time.perf_counter()
        _ = v1_pred.predict(q, hw_ctx, CANDIDATE_MODELS, use_embedding_cache=True)
        cached_router_lats.append((time.perf_counter() - t0) * 1000.0)
    v1_pred.embedding_provider.unload()

    # 2. Train & evaluate comparative architectures on frozen Phase 3 splits (train=717, val=150, test=150)
    train_s = load_dataset_samples(Path("datasets/processed/train.jsonl"))
    val_s = load_dataset_samples(Path("datasets/processed/validation.jsonl"))
    test_s = load_dataset_samples(Path("datasets/processed/test.jsonl"))
    all_map = {s.sample_id: s for s in [*train_s, *val_s, *test_s]}

    labels = _load_labels(Path("datasets/processed/model_performance.jsonl"))
    tr_lbls = [l for l in labels if l.split == "train"]
    va_lbls = [l for l in labels if l.split == "validation"]
    te_lbls = [l for l in labels if l.split == "test"]
    catalog = compute_candidate_training_priors(tr_lbls, default_candidate_catalog())

    tr_ds = assemble_split_dataset("train", train_s, tr_lbls, CANDIDATE_MODELS, catalog)
    va_ds = assemble_split_dataset("validation", val_s, va_lbls, CANDIDATE_MODELS, catalog)
    te_ds = assemble_split_dataset("test", test_s, te_lbls, CANDIDATE_MODELS, catalog)

    # 2a. Fit TfidfSvd (64-d) strictly on train prompts and measure latency + RSS
    t0 = time.perf_counter()
    tfidf = TfidfSvdEmbeddingProvider(n_components=64, cache=None).fit(list(dict.fromkeys(tr_ds.prompts)))
    tfidf_fit_ms = (time.perf_counter() - t0) * 1000.0
    tfidf_single_lats: list[float] = []
    for q in sample_prompts[:20]:
        res = tfidf.embed_texts([q], use_cache=False)
        tfidf_single_lats.append(float(res.embed_duration_ms))

    tr_tfidf = tfidf.embed_texts(tr_ds.prompts, use_cache=False).vectors
    va_tfidf = tfidf.embed_texts(va_ds.prompts, use_cache=False).vectors
    te_tfidf = tfidf.embed_texts(te_ds.prompts, use_cache=False).vectors

    cfg_mlp = TrainingConfig(
        seed=42,
        learning_rate=1e-3,
        weight_decay=1e-3,
        batch_size=32,
        max_epochs=80,
        early_stopping_patience=12,
        proj_dim=64,
        hidden1=64,
        hidden2=32,
        dropout=0.1,
        activation="gelu",
        use_layernorm=True,
        use_fc2=False,
        loss_weights=MultiTaskLossWeights(quality=1.0, latency=0.5, memory=0.5),
    )

    def _eval_variant(
        name: str,
        active_groups: tuple[str, ...],
        tr_e: np.ndarray,
        va_e: np.ndarray,
        te_e: np.ndarray,
        emb_id: str,
        emb_ver: str,
        emb_dim: int,
    ) -> dict[str, Any]:
        schema = FeatureSchema.build(
            embedding_model_id=emb_id,
            embedding_model_version=emb_ver,
            embedding_dim=emb_dim,
            active_groups=active_groups,  # type: ignore[arg-type]
        )
        prep = FeaturePreprocessor(schema)
        X_tr = prep.fit_transform(prep.build_raw_matrix(tr_ds.prompts, tr_e, tr_ds.hardware_contexts, tr_ds.candidates)).X
        X_va = prep.transform(prep.build_raw_matrix(va_ds.prompts, va_e, va_ds.hardware_contexts, va_ds.candidates)).X
        X_te = prep.transform(prep.build_raw_matrix(te_ds.prompts, te_e, te_ds.hardware_contexts, te_ds.candidates)).X

        trained = train_multitask_router(X_tr, tr_ds, X_va, va_ds, cfg_mlp)
        model = trained["model"]
        model.eval()
        import torch
        with torch.no_grad():
            va_q, va_l, va_m = model(torch.from_numpy(X_va))
            te_q, te_l, te_m = model(torch.from_numpy(X_te))
        va_q_np = va_q.squeeze(-1).numpy()
        va_l_np = va_l.squeeze(-1).numpy()
        va_m_np = va_m.squeeze(-1).numpy()
        te_q_np = te_q.squeeze(-1).numpy()
        te_l_np = te_l.squeeze(-1).numpy()
        te_m_np = te_m.squeeze(-1).numpy()
        scaler = TemperatureScaler().fit(va_q_np[va_ds.quality_mask], va_ds.y_quality[va_ds.quality_mask])
        va_eval = evaluate_head_predictions(va_ds, va_q_np, va_l_np, va_m_np, scaler=scaler)
        te_eval = evaluate_head_predictions(te_ds, te_q_np, te_l_np, te_m_np, scaler=scaler)

        # Also compare lightweight LogisticRegression on the same features
        lr = SklearnCorrectnessRouter("logistic_regression").fit(X_tr[tr_ds.quality_mask], tr_ds.y_quality[tr_ds.quality_mask])
        lr_probs = lr.predict_probs_matrix(X_te)
        from sklearn.metrics import accuracy_score, roc_auc_score
        mask = te_ds.quality_mask
        y_true = te_ds.y_quality[mask]
        lr_p = lr_probs[mask]
        return {
            "variant": name,
            "input_dim": int(X_tr.shape[1]),
            "mlp_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "val_roc_auc": round(float(va_eval["quality_head"]["roc_auc"]), 4),
            "test_roc_auc": round(float(te_eval["quality_head"]["roc_auc"]), 4),
            "test_pr_auc": round(float(te_eval["quality_head"]["pr_auc"]), 4),
            "test_accuracy": round(float(te_eval["quality_head"]["accuracy"]), 4),
            "test_ece": round(float((te_eval["quality_head"].get("calibration_calibrated") or te_eval["quality_head"]["calibration_raw"])["ece"]), 4),
            "test_latency_med_ae_ms": round(float(te_eval["latency_head"]["median_abs_error_ms"]), 2),
            "test_memory_mae_mb": round(float(te_eval["memory_head"]["mae_mb"]), 2),
            "logreg_test_roc_auc": round(float(roc_auc_score(y_true, lr_p)), 4),
            "logreg_test_accuracy": round(float(accuracy_score(y_true, (lr_p >= 0.5).astype(int))), 4),
        }

    v2_tfidf_res = _eval_variant(
        "tfidf_svd_64_mlp",
        ("lexical", "semantic", "hardware", "candidate"),
        tr_tfidf,
        va_tfidf,
        te_tfidf,
        tfidf.model_id,
        tfidf.model_version,
        tfidf.embedding_dim,
    )
    lex_only_res = _eval_variant(
        "lexical_hardware_candidate_only_mlp",
        ("lexical", "hardware", "candidate"),
        np.zeros((len(tr_ds.prompts), 0), dtype=np.float32),
        np.zeros((len(va_ds.prompts), 0), dtype=np.float32),
        np.zeros((len(te_ds.prompts), 0), dtype=np.float32),
        "none",
        "none_v1",
        0,
    )

    p3_report = json.loads(Path("results/router_phase3/test_evaluation_report.json").read_text(encoding="utf-8"))
    qh_v1 = p3_report["test_head_metrics"]["quality_head"]
    lh_v1 = p3_report["test_head_metrics"]["latency_head"]
    mh_v1 = p3_report["test_head_metrics"]["memory_head"]

    out = {
        "micro_benchmarks": {
            "minilm_cold_load_ms": round(cold_minilm_load_ms, 2),
            "minilm_rss_delta_mb": round(minilm_rss_delta_mb, 2),
            "minilm_warm_uncached_mean_ms": round(statistics.mean(uncached_lats), 2),
            "minilm_warm_uncached_p95_ms": round(_pct95(uncached_lats), 2),
            "embedding_memory_cache_hit_mean_ms": round(statistics.mean(mem_hit_lats), 3),
            "embedding_memory_cache_hit_p95_ms": round(_pct95(mem_hit_lats), 3),
            "embedding_sqlite_cache_hit_mean_ms": round(statistics.mean(sqlite_hit_lats), 3),
            "embedding_sqlite_cache_hit_p95_ms": round(_pct95(sqlite_hit_lats), 3),
            "tfidf_svd_fit_train_ms": round(tfidf_fit_ms, 2),
            "tfidf_svd_transform_mean_ms": round(statistics.mean(tfidf_single_lats), 3),
            "lexical_extract_mean_ms": round(statistics.mean(lex_lats), 4),
            "hardware_snapshot_refresh_mean_ms": round(statistics.mean(hw_lats), 2),
            "cached_v1_router_predict_mean_ms": round(statistics.mean(cached_router_lats), 3),
            "cached_v1_router_predict_p95_ms": round(_pct95(cached_router_lats), 3),
        },
        "architecture_comparison_frozen_test": [
            {
                "variant": "v1_minilm_384_mlp (frozen Phase 3)",
                "input_dim": 424,
                "mlp_params": 31683,
                "test_roc_auc": round(float(qh_v1["roc_auc"]), 4),
                "test_pr_auc": round(float(qh_v1["pr_auc"]), 4),
                "test_accuracy": round(float(qh_v1["accuracy"]), 4),
                "test_ece": round(float((qh_v1.get("calibration_calibrated") or qh_v1["calibration_raw"])["ece"]), 4),
                "test_latency_med_ae_ms": round(float(lh_v1["median_abs_error_ms"]), 2),
                "test_memory_mae_mb": round(float(mh_v1["mae_mb"]), 2),
                "extra_rss_mb": round(minilm_rss_delta_mb, 1),
            },
            v2_tfidf_res,
            lex_only_res,
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(run_ablation(), indent=2))
