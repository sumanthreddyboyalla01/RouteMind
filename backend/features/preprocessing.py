"""Training-only feature normalization and matrix assembly for RouteMind."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from pydantic import BaseModel

from backend.features.extractor import (
    CandidateModelMetadata,
    HardwareContext,
    extract_candidate_feature_dict,
    extract_hardware_feature_dict,
    extract_lexical_features,
)
from backend.features.schema import FeatureGroup, FeatureSchema


class FeatureMatrixBundle(BaseModel):
    """Aligned feature matrix plus group provenance for model training and evaluation."""

    model_config = {"arbitrary_types_allowed": True}

    X: Any  # np.ndarray float32 (N, F)
    feature_names: list[str]
    group_slices: dict[FeatureGroup, tuple[int, int]]


class FeaturePreprocessor:
    """Fits per-feature mean/std strictly on training data and transforms unseen splits."""

    def __init__(self, schema: FeatureSchema) -> None:
        self.schema = schema
        self._means: Optional[np.ndarray] = None
        self._stds: Optional[np.ndarray] = None
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def assemble_raw_vector(
        self,
        lexical_dict: dict[str, float],
        embedding_vec: np.ndarray,
        hardware_dict: dict[str, float],
        candidate_dict: dict[str, float],
    ) -> np.ndarray:
        """Assemble raw (unnormalized) feature vector strictly matching schema order."""
        parts: list[np.ndarray] = []
        for grp in self.schema.active_groups:
            if grp == "lexical":
                parts.append(
                    np.array(
                        [float(lexical_dict[c]) for c in self.schema.lexical_features],
                        dtype=np.float32,
                    )
                )
            elif grp == "semantic":
                emb = np.asarray(embedding_vec, dtype=np.float32).reshape(-1)
                if emb.shape[0] != self.schema.embedding_dim:
                    raise ValueError(
                        f"Expected embedding dim {self.schema.embedding_dim}, got {emb.shape[0]}"
                    )
                parts.append(emb)
            elif grp == "hardware":
                parts.append(
                    np.array(
                        [float(hardware_dict[c]) for c in self.schema.hardware_features],
                        dtype=np.float32,
                    )
                )
            elif grp == "candidate":
                parts.append(
                    np.array(
                        [float(candidate_dict[c]) for c in self.schema.candidate_features],
                        dtype=np.float32,
                    )
                )
        return np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float32)

    def build_raw_matrix(
        self,
        prompts: Sequence[str],
        embeddings: np.ndarray,
        hardware_contexts: Sequence[HardwareContext],
        candidates: Sequence[CandidateModelMetadata],
    ) -> np.ndarray:
        """Vectorize a batch of (query, embedding, hardware_state, candidate_model) rows."""
        n = len(prompts)
        if not (len(embeddings) == len(hardware_contexts) == len(candidates) == n):
            raise ValueError("Input sequence lengths must match for feature assembly.")
        rows = []
        # Memoize lexical & hardware dicts by index/object if prompts repeat across candidates
        lex_cache: dict[str, dict[str, float]] = {}
        for i in range(n):
            p = prompts[i]
            if p not in lex_cache:
                lex_cache[p] = extract_lexical_features(p)
            hw_dict = extract_hardware_feature_dict(hardware_contexts[i])
            cand_dict = extract_candidate_feature_dict(candidates[i], hardware_contexts[i])
            rows.append(
                self.assemble_raw_vector(lex_cache[p], embeddings[i], hw_dict, cand_dict)
            )
        return np.vstack(rows).astype(np.float32) if rows else np.zeros((0, len(self.schema.all_feature_names())), dtype=np.float32)

    def fit(self, X_train: np.ndarray) -> "FeaturePreprocessor":
        """Compute standardization statistics strictly on the training matrix."""
        arr = np.asarray(X_train, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError("X_train must be a non-empty 2D array.")
        means = np.nanmean(arr, axis=0)
        means = np.where(np.isfinite(means), means, 0.0)
        stds = np.nanstd(arr, axis=0)
        stds = np.where((np.isfinite(stds)) & (stds > 1e-6), stds, 1.0)
        # Keep semantic embeddings unit-scaled (mean 0, std 1) if already normalized?
        # Scaling non-semantic columns while preserving semantic norm avoids inflating noise.
        slices = self.schema.group_slices()
        if "semantic" in slices:
            s_lo, s_hi = slices["semantic"]
            means[s_lo:s_hi] = 0.0
            stds[s_lo:s_hi] = 1.0
        self._means = means.astype(np.float32)
        self._stds = stds.astype(np.float32)
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> FeatureMatrixBundle:
        """Apply fitted training normalization to any split."""
        if not self._fitted or self._means is None or self._stds is None:
            raise RuntimeError("FeaturePreprocessor must be fitted on training data before transform.")
        arr = np.asarray(X, dtype=np.float32).copy()
        # Impute any non-finite values with fitted training means
        bad_mask = ~np.isfinite(arr)
        if np.any(bad_mask):
            col_indices = np.where(bad_mask)[1]
            arr[bad_mask] = self._means[col_indices]
        normed = (arr - self._means) / self._stds
        return FeatureMatrixBundle(
            X=normed.astype(np.float32),
            feature_names=self.schema.all_feature_names(),
            group_slices=self.schema.group_slices(),
        )

    def fit_transform(self, X_train: np.ndarray) -> FeatureMatrixBundle:
        self.fit(X_train)
        return self.transform(X_train)

    def to_dict(self) -> dict[str, Any]:
        if not self._fitted or self._means is None or self._stds is None:
            raise RuntimeError("Cannot serialize unfitted FeaturePreprocessor.")
        return {
            "schema": self.schema.model_dump(),
            "means": self._means.tolist(),
            "stds": self._stds.tolist(),
        }

    def save(self, path: Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeaturePreprocessor":
        schema = FeatureSchema.model_validate(payload["schema"])
        obj = cls(schema)
        obj._means = np.asarray(payload["means"], dtype=np.float32)
        obj._stds = np.asarray(payload["stds"], dtype=np.float32)
        obj._fitted = True
        return obj

    @classmethod
    def load(cls, path: Path) -> "FeaturePreprocessor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
