"""Validation-selected warning thresholds and reliability summaries."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator


def _binary_probabilities(y_true, probabilities) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true)
    values = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or values.ndim != 1:
        raise ValueError("labels and probabilities must be one-dimensional")
    if labels.shape != values.shape or labels.size == 0:
        raise ValueError("labels and probabilities must have the same non-zero length")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must contain only binary 0/1 values")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    return labels.astype(int, copy=False), values


def select_failure_threshold(
    y_validation,
    p_failure_validation,
    *,
    target_fpr: float,
) -> float:
    """Select the most permissive validation threshold within a success FPR budget."""
    labels, probabilities = _binary_probabilities(
        y_validation, p_failure_validation
    )
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError("target_fpr must lie in [0, 1]")
    success_probabilities = probabilities[labels == 1]
    if not success_probabilities.size:
        raise ValueError("validation labels must include at least one success")

    upper_guard = np.nextafter(success_probabilities.max(), np.inf)
    candidates = np.unique(np.concatenate(([0.0], success_probabilities, [upper_guard])))
    for threshold in candidates:
        realized_fpr = np.mean(success_probabilities >= threshold)
        if realized_fpr <= target_fpr:
            return float(threshold)
    raise RuntimeError("could not select a failure threshold")


def select_failure_thresholds(
    y_validation,
    p_failure_validation,
    *,
    target_fprs: Iterable[float] = (0.05, 0.10),
) -> dict[float, float]:
    """Select and freeze thresholds for multiple validation FPR budgets."""
    return {
        float(target): select_failure_threshold(
            y_validation,
            p_failure_validation,
            target_fpr=float(target),
        )
        for target in target_fprs
    }


def apply_failure_threshold(p_failure, threshold: float) -> np.ndarray:
    """Apply a frozen failure-risk threshold to new rows."""
    probabilities = np.asarray(p_failure, dtype=float)
    if probabilities.ndim != 1:
        raise ValueError("p_failure must be one-dimensional")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("p_failure must be finite and lie in [0, 1]")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be a finite non-negative number")
    return probabilities >= threshold


def failure_warning_metrics(y_true, p_failure, threshold: float) -> dict[str, float]:
    """Summarize a frozen early-warning operating point."""
    labels, probabilities = _binary_probabilities(y_true, p_failure)
    alerts = apply_failure_threshold(probabilities, threshold)
    success_mask = labels == 1
    failure_mask = labels == 0
    return {
        "realized_fpr": (
            float(alerts[success_mask].mean())
            if success_mask.any()
            else float("nan")
        ),
        "failure_recall": (
            float(alerts[failure_mask].mean())
            if failure_mask.any()
            else float("nan")
        ),
        "alert_precision": (
            float((labels[alerts] == 0).mean()) if alerts.any() else float("nan")
        ),
        "alert_fraction": float(alerts.mean()),
    }


def reliability_data(
    y_true,
    probabilities,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> pd.DataFrame:
    """Return non-empty reliability bins for positive-class probabilities."""
    labels, values = _binary_probabilities(y_true, probabilities)
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)))
        if edges.size == 1:
            edges = np.array([edges[0], edges[0]])
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")

    bin_ids = np.digitize(values, edges[1:-1], right=False)
    rows = []
    for bin_id in np.unique(bin_ids):
        mask = bin_ids == bin_id
        rows.append(
            {
                "bin": int(bin_id),
                "bin_lower": float(edges[bin_id]),
                "bin_upper": float(edges[bin_id + 1]),
                "mean_predicted": float(values[mask].mean()),
                "fraction_positive": float(labels[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def calibrate_fitted_classifier(
    estimator,
    X_validation,
    y_validation,
    *,
    method: str = "sigmoid",
):
    """Calibrate an already fitted estimator using disjoint validation rows."""
    labels = np.asarray(y_validation)
    if np.unique(labels).size != 2:
        raise ValueError("calibration requires both outcome classes")
    minimum_class_count = int(np.unique(labels, return_counts=True)[1].min())
    if minimum_class_count < 2:
        raise ValueError("calibration requires at least two rows from each class")
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(estimator),
        method=method,
        cv=min(5, minimum_class_count),
    )
    calibrator.fit(X_validation, labels)
    return calibrator
