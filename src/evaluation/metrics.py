"""Core probability metrics for success and failure prediction."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def classification_metrics(y_true, p_success) -> dict[str, float]:
    """Evaluate success probabilities, treating failure as positive for PR-AUC."""
    labels = np.asarray(y_true)
    probabilities = np.asarray(p_success, dtype=float)

    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("y_true and p_success must be one-dimensional")
    if labels.shape != probabilities.shape or labels.size == 0:
        raise ValueError("y_true and p_success must have the same non-zero length")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("y_true must contain only binary 0/1 labels")
    if not np.isfinite(probabilities).all():
        raise ValueError("p_success must contain only finite values")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("p_success must lie in [0, 1]")

    has_both_classes = np.unique(labels).size == 2
    failure_labels = 1 - labels
    failure_probabilities = 1.0 - probabilities

    return {
        "roc_auc": (
            float(roc_auc_score(labels, probabilities))
            if has_both_classes
            else float("nan")
        ),
        "failure_pr_auc": (
            float(average_precision_score(failure_labels, failure_probabilities))
            if has_both_classes
            else float("nan")
        ),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
    }


compute_metrics = classification_metrics
