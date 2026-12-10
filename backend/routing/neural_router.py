"""Portable NumPy inference implementation of RouteMind's Multi-Task MLP."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np

from backend.routing.calibration import TemperatureScaler, sigmoid_array
from backend.routing.policy import CandidatePrediction

ActivationName = Literal["relu", "gelu"]


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def _activate(x: np.ndarray, name: ActivationName) -> np.ndarray:
    if name == "relu":
        return np.maximum(0.0, x)
    if name == "gelu":
        # Fast exact erf via numpy/math
        return _gelu(x)
    raise ValueError(f"Unsupported activation: {name}")


class NumpyMultiTaskMLP:
    """Dependency-minimal NumPy forward pass matching training MultiTaskRouterNet exactly."""

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        config: dict[str, Any],
        scaler: Optional[TemperatureScaler] = None,
    ) -> None:
        self.weights = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.config = dict(config)
        self.activation: ActivationName = str(config.get("activation", "gelu")).lower()  # type: ignore[assignment]
        self.input_dim = int(config["input_dim"])
        self.scaler = scaler or TemperatureScaler(temperature=1.0, fitted=False)

    def forward_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (quality_logits, pred_log_latency, pred_memory_mb) for shape (N, D)."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.input_dim:
            raise ValueError(f"Expected input shape (N, {self.input_dim}), got {arr.shape}")

        # Shared trunk: Linear(input->proj) -> act -> Linear(proj->h1) -> act -> Linear(h1->h2) -> act
        h = arr @ self.weights["proj.weight"].T + self.weights["proj.bias"]
        if "ln_proj.weight" in self.weights:
            mean = np.mean(h, axis=-1, keepdims=True)
            var = np.var(h, axis=-1, keepdims=True)
            h = (h - mean) / np.sqrt(var + 1e-5)
            h = h * self.weights["ln_proj.weight"] + self.weights["ln_proj.bias"]
        h = _activate(h, self.activation)

        h = h @ self.weights["fc1.weight"].T + self.weights["fc1.bias"]
        h = _activate(h, self.activation)

        if "fc2.weight" in self.weights:
            h = h @ self.weights["fc2.weight"].T + self.weights["fc2.bias"]
            h = _activate(h, self.activation)

        q_logit = (h @ self.weights["head_quality.weight"].T + self.weights["head_quality.bias"]).reshape(-1)
        log_lat = (h @ self.weights["head_latency.weight"].T + self.weights["head_latency.bias"]).reshape(-1)
        mem_mb = (h @ self.weights["head_memory.weight"].T + self.weights["head_memory.bias"]).reshape(-1)
        return q_logit, log_lat, mem_mb

    def predict_candidates(
        self,
        X_candidates: np.ndarray,
        candidate_ids: Sequence[str],
    ) -> list[CandidatePrediction]:
        if len(candidate_ids) != X_candidates.shape[0]:
            raise ValueError("candidate_ids length must match X_candidates rows.")
        q_logits, log_lats, mem_mbs = self.forward_batch(X_candidates)
        p_raw = sigmoid_array(q_logits)
        p_cal = self.scaler.predict_proba(q_logits)

        preds: list[CandidatePrediction] = []
        for idx, cid in enumerate(candidate_ids):
            log_l = float(np.clip(log_lats[idx], 0.0, 14.0))
            lat_ms = max(0.0, float(np.expm1(log_l)))
            mem_val = max(0.0, float(mem_mbs[idx]))
            preds.append(
                CandidatePrediction(
                    model_id=cid,
                    p_correct_raw=float(p_raw[idx]),
                    p_correct_calibrated=float(p_cal[idx]),
                    quality_logit=float(q_logits[idx]),
                    pred_log_latency=log_l,
                    pred_latency_ms=lat_ms,
                    pred_memory_mb=mem_val,
                )
            )
        return preds

    @classmethod
    def load(cls, weights_npz: Path, config_json: Path, calibration_json: Optional[Path] = None) -> "NumpyMultiTaskMLP":
        cfg = json.loads(Path(config_json).read_text(encoding="utf-8"))
        npz = np.load(Path(weights_npz), allow_pickle=False)
        weights = {k: npz[k] for k in npz.files}
        scaler = None
        if calibration_json is not None and Path(calibration_json).exists():
            scaler = TemperatureScaler.from_dict(
                json.loads(Path(calibration_json).read_text(encoding="utf-8"))
            )
        return cls(weights=weights, config=cfg, scaler=scaler)
