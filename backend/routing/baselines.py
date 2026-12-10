"""Baseline routing predictors and heuristic strategies for fair Phase 3 comparison."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Optional, Sequence

import numpy as np

from backend.features.extractor import (
    CandidateModelMetadata,
    HardwareContext,
    extract_lexical_features,
)
from backend.routing.calibration import sigmoid_array
from backend.routing.policy import CandidatePrediction


class BaseCandidatePredictor:
    """Common candidate scoring interface shared by heuristic, classical ML, and neural routers."""

    name: str

    def predict_candidates(
        self,
        prompts: Sequence[str],
        embeddings: np.ndarray,
        hardware_contexts: Sequence[HardwareContext],
        candidate_catalog: dict[str, CandidateModelMetadata],
        candidate_ids: Sequence[str],
    ) -> dict[int, list[CandidatePrediction]]:
        raise NotImplementedError


class AlwaysModelPredictor(BaseCandidatePredictor):
    """Baseline always preferring a fixed candidate (when feasible)."""

    def __init__(self, target_model: str) -> None:
        self.target_model = target_model
        self.name = f"always_{target_model}"

    def predict_candidates(
        self,
        prompts: Sequence[str],
        embeddings: np.ndarray,
        hardware_contexts: Sequence[HardwareContext],
        candidate_catalog: dict[str, CandidateModelMetadata],
        candidate_ids: Sequence[str],
    ) -> dict[int, list[CandidatePrediction]]:
        out: dict[int, list[CandidatePrediction]] = {}
        for i in range(len(prompts)):
            preds: list[CandidatePrediction] = []
            for cid in candidate_ids:
                meta = candidate_catalog[cid]
                prob = 0.99 if cid == self.target_model else 0.01
                lat = max(1.0, float(meta.hist_mean_latency_ms))
                preds.append(
                    CandidatePrediction(
                        model_id=cid,
                        p_correct_raw=prob,
                        p_correct_calibrated=prob,
                        pred_log_latency=math.log1p(lat),
                        pred_latency_ms=lat,
                        pred_memory_mb=float(meta.hist_mean_private_mb),
                    )
                )
            out[i] = preds
        return out


class RandomPredictor(BaseCandidatePredictor):
    """Deterministic seeded random baseline over feasible candidates."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self.name = f"random_seed_{seed}"

    def predict_candidates(
        self,
        prompts: Sequence[str],
        embeddings: np.ndarray,
        hardware_contexts: Sequence[HardwareContext],
        candidate_catalog: dict[str, CandidateModelMetadata],
        candidate_ids: Sequence[str],
    ) -> dict[int, list[CandidatePrediction]]:
        out: dict[int, list[CandidatePrediction]] = {}
        ordered = sorted(candidate_ids)
        for i, prompt in enumerate(prompts):
            digest = hashlib.sha256(f"{self.seed}:{i}:{prompt}".encode("utf-8")).hexdigest()
            rng = random.Random(int(digest[:16], 16))
            chosen = rng.choice(ordered)
            preds: list[CandidatePrediction] = []
            for cid in ordered:
                meta = candidate_catalog[cid]
                prob = 0.85 if cid == chosen else 0.15
                lat = max(1.0, float(meta.hist_mean_latency_ms))
                preds.append(
                    CandidatePrediction(
                        model_id=cid,
                        p_correct_raw=prob,
                        p_correct_calibrated=prob,
                        pred_log_latency=math.log1p(lat),
                        pred_latency_ms=lat,
                        pred_memory_mb=float(meta.hist_mean_private_mb),
                    )
                )
            out[i] = preds
        return out


class QueryLengthHeuristicPredictor(BaseCandidatePredictor):
    """Rule-based heuristic selecting the smallest model on short queries and larger on long."""

    def __init__(
        self,
        char_threshold: int = 160,
        small_model: str = "qwen2.5:0.5b",
        large_model: str = "qwen2.5:1.5b",
    ) -> None:
        self.char_threshold = int(char_threshold)
        self.small_model = small_model
        self.large_model = large_model
        self.name = f"query_length_heuristic_{char_threshold}"

    def predict_candidates(
        self,
        prompts: Sequence[str],
        embeddings: np.ndarray,
        hardware_contexts: Sequence[HardwareContext],
        candidate_catalog: dict[str, CandidateModelMetadata],
        candidate_ids: Sequence[str],
    ) -> dict[int, list[CandidatePrediction]]:
        out: dict[int, list[CandidatePrediction]] = {}
        for i, p in enumerate(prompts):
            prefer = self.small_model if len(p or "") <= self.char_threshold else self.large_model
            preds: list[CandidatePrediction] = []
            for cid in candidate_ids:
                meta = candidate_catalog[cid]
                prob = 0.70 if cid == prefer else 0.40
                lat = max(1.0, float(meta.hist_mean_latency_ms))
                preds.append(
                    CandidatePrediction(
                        model_id=cid,
                        p_correct_raw=prob,
                        p_correct_calibrated=prob,
                        pred_log_latency=math.log1p(lat),
                        pred_latency_ms=lat,
                        pred_memory_mb=float(meta.hist_mean_private_mb),
                    )
                )
            out[i] = preds
        return out


class ResourceAwareHeuristicPredictor(BaseCandidatePredictor):
    """Deterministic heuristic combining lexical difficulty indicators + RAM headroom."""

    def __init__(
        self,
        ram_headroom_threshold_mb: float = 3072.0,
        small_model: str = "qwen2.5:0.5b",
        large_model: str = "qwen2.5:1.5b",
    ) -> None:
        self.ram_headroom_threshold_mb = float(ram_headroom_threshold_mb)
        self.small_model = small_model
        self.large_model = large_model
        self.name = "resource_aware_heuristic"

    def predict_candidates(
        self,
        prompts: Sequence[str],
        embeddings: np.ndarray,
        hardware_contexts: Sequence[HardwareContext],
        candidate_catalog: dict[str, CandidateModelMetadata],
        candidate_ids: Sequence[str],
    ) -> dict[int, list[CandidatePrediction]]:
        out: dict[int, list[CandidatePrediction]] = {}
        for i, p in enumerate(prompts):
            lex = extract_lexical_features(p)
            hw = hardware_contexts[i]
            # Complex signals: long prompt, code syntax, structured multi-part, math operators
            is_complex = (
                lex["char_length"] > 180.0
                or lex["code_like_token_density"] > 0.03
                or lex["arithmetic_operator_density"] > 0.03
                or lex["has_structured_context_marker"] > 0.5
            )
            prefer = (
                self.large_model
                if (is_complex and hw.available_ram_mb >= self.ram_headroom_threshold_mb)
                else self.small_model
            )
            preds: list[CandidatePrediction] = []
            for cid in candidate_ids:
                meta = candidate_catalog[cid]
                prob = 0.72 if cid == prefer else 0.45
                lat = max(1.0, float(meta.hist_mean_latency_ms))
                preds.append(
                    CandidatePrediction(
                        model_id=cid,
                        p_correct_raw=prob,
                        p_correct_calibrated=prob,
                        pred_log_latency=math.log1p(lat),
                        pred_latency_ms=lat,
                        pred_memory_mb=float(meta.hist_mean_private_mb),
                    )
                )
            out[i] = preds
        return out


class SklearnCorrectnessRouter(BaseCandidatePredictor):
    """Classical ML baseline predicting per-candidate correctness + empirical cost lookup."""

    def __init__(self, estimator_kind: str = "logistic_regression", random_state: int = 42) -> None:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression

        self.estimator_kind = estimator_kind
        self.name = estimator_kind
        if estimator_kind == "logistic_regression":
            self.model: Any = LogisticRegression(C=0.25, max_iter=1000, random_state=random_state)
        elif estimator_kind in ("tree_gbdt", "hist_gbdt"):
            self.model = HistGradientBoostingClassifier(
                max_depth=4,
                max_iter=80,
                learning_rate=0.05,
                min_samples_leaf=15,
                l2_regularization=1.0,
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unsupported classical estimator: {estimator_kind}")
        self._fitted = False

    def fit(self, X_train: np.ndarray, y_correct_train: np.ndarray) -> "SklearnCorrectnessRouter":
        self.model.fit(X_train, y_correct_train.astype(int))
        self._fitted = True
        return self

    def predict_probs_matrix(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"{self.name} must be fitted before predict.")
        probs = self.model.predict_proba(X)[:, 1]
        return np.asarray(probs, dtype=np.float64)

    def predict_candidates_from_matrix(
        self,
        X_grouped: Sequence[np.ndarray],
        candidate_catalog: dict[str, CandidateModelMetadata],
        candidate_ids: Sequence[str],
    ) -> dict[int, list[CandidatePrediction]]:
        out: dict[int, list[CandidatePrediction]] = {}
        for i, X_q in enumerate(X_grouped):
            probs = self.predict_probs_matrix(X_q)
            preds: list[CandidatePrediction] = []
            for j, cid in enumerate(candidate_ids):
                meta = candidate_catalog[cid]
                lat = max(1.0, float(meta.hist_mean_latency_ms))
                preds.append(
                    CandidatePrediction(
                        model_id=cid,
                        p_correct_raw=float(probs[j]),
                        p_correct_calibrated=float(probs[j]),
                        pred_log_latency=math.log1p(lat),
                        pred_latency_ms=lat,
                        pred_memory_mb=float(meta.hist_mean_private_mb),
                    )
                )
            out[i] = preds
        return out
