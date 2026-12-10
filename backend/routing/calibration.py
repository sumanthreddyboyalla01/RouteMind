"""Probability calibration metrics, reliability diagrams, and temperature scaling."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field


def sigmoid_array(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    clipped = np.clip(arr, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def brier_score(y_true: Sequence[float], y_prob: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.size == 0:
        raise ValueError("Cannot compute Brier score on empty array.")
    return float(np.mean((yp - yt) ** 2))


def binary_log_loss(
    y_true: Sequence[float], y_prob: Sequence[float], eps: float = 1e-7
) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    if yt.size == 0:
        raise ValueError("Cannot compute log loss on empty array.")
    return float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))


def expected_calibration_error(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute ECE and equal-width reliability diagram bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = yt.size
    if n == 0:
        raise ValueError("Cannot compute ECE on empty array.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins.append(
                {
                    "bin_index": i,
                    "bin_lower": lo,
                    "bin_upper": hi,
                    "count": 0,
                    "mean_confidence": None,
                    "empirical_accuracy": None,
                    "abs_gap": None,
                }
            )
            continue
        conf = float(np.mean(yp[mask]))
        acc = float(np.mean(yt[mask]))
        gap = abs(acc - conf)
        ece += (cnt / n) * gap
        bins.append(
            {
                "bin_index": i,
                "bin_lower": lo,
                "bin_upper": hi,
                "count": cnt,
                "mean_confidence": conf,
                "empirical_accuracy": acc,
                "abs_gap": gap,
            }
        )
    return float(ece), bins


class CalibrationReport(BaseModel):
    """Calibration metrics before and after probability scaling."""

    sample_count: int
    brier_score: float
    log_loss: float
    ece: float
    n_bins: int
    reliability_bins: list[dict[str, Any]] = Field(default_factory=list)


def evaluate_calibration(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> CalibrationReport:
    ece, bins = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    return CalibrationReport(
        sample_count=len(y_true),
        brier_score=brier_score(y_true, y_prob),
        log_loss=binary_log_loss(y_true, y_prob),
        ece=ece,
        n_bins=n_bins,
        reliability_bins=bins,
    )


class TemperatureScaler:
    """Validation-fitted scalar temperature scaler over quality logits."""

    def __init__(
        self,
        temperature: float = 1.0,
        fitted: bool = False,
        calibration_samples: int = 0,
        limited_data_warning: Optional[str] = None,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("Temperature must be strictly positive.")
        self.temperature = float(temperature)
        self.fitted = bool(fitted)
        self.calibration_samples = int(calibration_samples)
        self.limited_data_warning = limited_data_warning

    def fit(
        self,
        logits: Sequence[float],
        y_true: Sequence[float],
        min_temp: float = 0.2,
        max_temp: float = 5.0,
    ) -> "TemperatureScaler":
        """Fit temperature strictly on validation/calibration data via bounded NLL search."""
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)
        self.calibration_samples = int(y.size)
        if y.size < 20 or len(np.unique(y)) < 2:
            self.temperature = 1.0
            self.fitted = False
            self.limited_data_warning = (
                "Insufficient or single-class calibration set (<20 samples); keeping T=1.0."
            )
            return self

        def nll(temp: float) -> float:
            probs = sigmoid_array(z / temp)
            return binary_log_loss(y, probs)

        # Deterministic coarse-to-fine grid search (zero external optimizer dependence)
        grid = np.linspace(min_temp, max_temp, 241)
        best_t = float(min(grid, key=lambda t: nll(float(t))))
        lo = max(min_temp, best_t - 0.05)
        hi = min(max_temp, best_t + 0.05)
        fine_grid = np.linspace(lo, hi, 201)
        best_t = float(min(fine_grid, key=lambda t: nll(float(t))))

        self.temperature = best_t
        self.fitted = True
        self.limited_data_warning = (
            f"Calibrated on n={y.size} validation observations; uncertainty remains."
            if y.size < 200
            else None
        )
        return self

    def predict_proba(self, logits: Sequence[float] | np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64)
        return sigmoid_array(z / self.temperature)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "temperature_scaling",
            "temperature": self.temperature,
            "fitted": self.fitted,
            "calibration_samples": self.calibration_samples,
            "limited_data_warning": self.limited_data_warning,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TemperatureScaler":
        return cls(
            temperature=float(payload.get("temperature", 1.0)),
            fitted=bool(payload.get("fitted", False)),
            calibration_samples=int(payload.get("calibration_samples", 0)),
            limited_data_warning=payload.get("limited_data_warning"),
        )
