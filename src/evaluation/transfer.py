"""Lightweight evaluation for train-domain to test-domain transfer."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.evaluation.calibration import failure_warning_metrics
from src.evaluation.metrics import classification_metrics


def _success_probabilities(probability_source, X=None) -> np.ndarray:  # noqa: N803
    values = probability_source(X) if callable(probability_source) else probability_source
    probabilities = np.asarray(values, dtype=float)
    if probabilities.ndim == 2 and probabilities.shape[1] == 2:
        probabilities = probabilities[:, 1]
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional or have two class columns")
    return probabilities


def evaluate_domain_transfer(
    y_true,
    probability_source: np.ndarray | Callable,
    *,
    train_domain: str,
    test_domain: str,
    X=None,  # noqa: N803 - conventional feature-matrix name
    failure_threshold: float | None = None,
) -> dict[str, str | int | float]:
    """Evaluate arrays or a fitted ``predict_proba``-style callback on one domain."""
    p_success = _success_probabilities(probability_source, X)
    metrics: dict[str, str | int | float] = {
        "train_domain": train_domain,
        "test_domain": test_domain,
        "n": int(p_success.size),
        **classification_metrics(y_true, p_success),
    }
    if failure_threshold is not None:
        metrics.update(
            failure_warning_metrics(y_true, 1.0 - p_success, failure_threshold)
        )
    return metrics


evaluate_transfer = evaluate_domain_transfer
