import numpy as np
import pandas as pd
import pytest

from src.evaluation.calibration import (
    apply_failure_threshold,
    calibrate_fitted_classifier,
    failure_warning_metrics,
    reliability_data,
    select_failure_threshold,
)
from src.evaluation.transfer import evaluate_domain_transfer
from src.reporting.figures import plot_calibration, plot_signal_emergence

import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression


def test_validation_threshold_respects_success_fpr_budget():
    y_validation = np.array([1, 1, 1, 1, 0, 0])
    p_failure_validation = np.array([0.01, 0.02, 0.05, 0.20, 0.30, 0.80])

    threshold = select_failure_threshold(
        y_validation, p_failure_validation, target_fpr=0.25
    )
    alerts = apply_failure_threshold(p_failure_validation, threshold)
    metrics = failure_warning_metrics(y_validation, p_failure_validation, threshold)

    assert threshold == pytest.approx(0.20)
    assert alerts.tolist() == [False, False, False, True, True, True]
    assert metrics["realized_fpr"] == 0.25
    assert metrics["failure_recall"] == 1.0


def test_tied_validation_scores_do_not_exceed_fpr_budget():
    threshold = select_failure_threshold(
        [1, 1, 1, 0], [0.8, 0.8, 0.1, 0.9], target_fpr=0.34
    )

    assert threshold > 0.8


def test_reliability_data_reports_non_empty_bins():
    data = reliability_data(
        [0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9], n_bins=2
    )

    assert data["count"].tolist() == [2, 2]
    assert data["mean_predicted"].tolist() == pytest.approx([0.15, 0.8])
    assert data["fraction_positive"].tolist() == [0.0, 1.0]


def test_transfer_helper_accepts_arrays_and_callbacks():
    labels = np.array([0, 1, 0, 1])
    probabilities = np.array([0.2, 0.8, 0.1, 0.7])
    array_result = evaluate_domain_transfer(
        labels,
        probabilities,
        train_domain="A",
        test_domain="B",
        failure_threshold=0.5,
    )
    callback_result = evaluate_domain_transfer(
        labels,
        lambda X: np.column_stack((1 - X, X)),
        X=probabilities,
        train_domain="A",
        test_domain="B",
    )

    assert array_result["roc_auc"] == 1.0
    assert array_result["failure_recall"] == 1.0
    assert callback_result["roc_auc"] == array_result["roc_auc"]
    assert callback_result["n"] == 4


def test_plot_helpers_save_and_close_figures(tmp_path):
    emergence = pd.DataFrame(
        {
            "checkpoint": [3, 5, 3, 5],
            "model": ["static_logistic", "static_logistic", "combined_logistic", "combined_logistic"],
            "failure_pr_auc": [0.55, 0.57, 0.62, 0.68],
        }
    )
    reliability = pd.concat(
        [
            reliability_data([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9], n_bins=2).assign(
                model="combined_logistic"
            )
        ],
        ignore_index=True,
    )

    emergence_path = plot_signal_emergence(emergence, tmp_path / "emergence.png")
    calibration_path = plot_calibration(reliability, tmp_path / "calibration.png")

    assert emergence_path.stat().st_size > 0
    assert calibration_path.stat().st_size > 0
    assert plt.get_fignums() == []


def test_fitted_classifier_uses_disjoint_validation_calibration():
    train_x = np.array([[0.0], [0.2], [0.8], [1.0]])
    train_y = np.array([0, 0, 1, 1])
    validation_x = np.array([[0.1], [0.3], [0.7], [0.9]])
    validation_y = np.array([0, 0, 1, 1])
    estimator = LogisticRegression().fit(train_x, train_y)

    calibrated = calibrate_fitted_classifier(
        estimator, validation_x, validation_y, method="sigmoid"
    )

    probabilities = calibrated.predict_proba(validation_x)[:, 1]
    assert probabilities.shape == (4,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
