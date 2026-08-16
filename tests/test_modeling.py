import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import classification_metrics
from src.models.baselines import PrevalenceClassifier
from src.models.tabular import (
    assert_no_forbidden_columns,
    build_model_suite,
    grouped_split,
    run_smoke_test,
    split_balance_audit,
)


def test_grouped_split_is_deterministic_and_has_no_leakage():
    frame = pd.DataFrame(
        {
            "instance_id": np.repeat([f"task-{index}" for index in range(20)], 2),
            "value": np.arange(40),
        }
    )

    first = grouped_split(frame, random_state=7)
    second = grouped_split(frame, random_state=7)

    pd.testing.assert_series_equal(first["split"], second["split"])
    assert first.groupby("instance_id")["split"].nunique().eq(1).all()
    assert first.drop_duplicates("instance_id")["split"].value_counts().to_dict() == {
        "train": 14,
        "validation": 3,
        "test": 3,
    }


def test_split_balance_audit_reports_observed_not_promised_balance():
    frame = pd.DataFrame(
        {
            "trajectory_id": [f"trace-{index}" for index in range(12)],
            "instance_id": np.repeat([f"task-{index}" for index in range(6)], 2),
            "domain": ["a", "b"] * 6,
            "resolved": [0, 1] * 6,
        }
    )
    assigned = grouped_split(
        frame,
        train_size=0.5,
        validation_size=1 / 6,
        test_size=1 / 3,
        random_state=3,
    )

    audit = split_balance_audit(assigned, categorical_columns=["domain"])

    assert set(audit["variable"]) == {"__OVERALL__", "domain"}
    overall = audit[audit["variable"] == "__OVERALL__"]
    assert overall["n_rows"].sum() == len(frame)
    assert overall["n_clusters"].sum() == frame["instance_id"].nunique()
    assert overall["row_fraction_within_level"].sum() == pytest.approx(1.0)


def test_forbidden_column_scanner_rejects_leakage():
    assert_no_forbidden_columns(["test_count", "error_rate"])

    with pytest.raises(ValueError, match="resolved"):
        assert_no_forbidden_columns(["test_count", "resolved"])
    with pytest.raises(ValueError, match="future_test_result"):
        assert_no_forbidden_columns(["future_test_result"])


def test_prevalence_classifier_predicts_training_prevalence():
    model = PrevalenceClassifier().fit(np.zeros((4, 1)), [0, 1, 1, 1])
    probabilities = model.predict_proba(np.zeros((2, 1)))

    np.testing.assert_allclose(probabilities, [[0.25, 0.75], [0.25, 0.75]])


def test_model_suite_contains_prespecified_models():
    models = build_model_suite(
        static_numeric=["issue_length"],
        static_categorical=["model"],
        telemetry_numeric=["test_count"],
    )

    assert set(models) == {
        "prevalence",
        "static_logistic",
        "telemetry_logistic",
        "combined_logistic",
        "hist_gradient_boosting",
    }


def test_probability_metrics_use_failure_as_pr_positive_class():
    metrics = classification_metrics([1, 1, 0, 0], [0.9, 0.8, 0.4, 0.1])

    assert metrics["roc_auc"] == 1.0
    assert metrics["failure_pr_auc"] == 1.0
    assert metrics["brier"] == pytest.approx(0.055)
    assert metrics["log_loss"] > 0.0


def test_full_model_smoke_test():
    results = run_smoke_test()

    assert len(results) == 5
    assert all(set(metrics) == {"roc_auc", "failure_pr_auc", "brier", "log_loss"} for metrics in results.values())
    assert all(np.isfinite(value) for metrics in results.values() for value in metrics.values())
