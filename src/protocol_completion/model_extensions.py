"""Shared fitting machinery for separate protocol-completion model extensions."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from src.evaluation.calibration import (
    calibrate_fitted_classifier,
    failure_warning_metrics,
    reliability_data,
    select_failure_thresholds,
)
from src.evaluation.metrics import classification_metrics
from src.models.tabular import (
    build_hist_gradient_boosting_pipeline,
    build_logistic_pipeline,
)
from src.protocol_completion.common import (
    DEFAULT_COMPLETION_CONFIG,
    atomic_csv,
    atomic_joblib,
    atomic_json,
    atomic_parquet,
    finish_stage,
)


MODEL_NAMES = ("combined_logistic", "hist_gradient_boosting")
STATIC_CATEGORICAL = ("model_family", "scaffold", "language", "category")


def registered_telemetry(registry_path: Path, frame: pd.DataFrame) -> list[str]:
    with registry_path.open(encoding="utf-8") as handle:
        registry = yaml.safe_load(handle)
    declared = [
        item["name"]
        for item in registry["features"]
        if item.get("online_safe") and item.get("deployable")
    ]
    missing = sorted(set(declared) - set(frame.columns))
    if missing:
        raise ValueError(f"registered online features missing: {', '.join(missing)}")
    return declared


def attach_frozen_split(frame: pd.DataFrame, split_mapping: pd.DataFrame) -> pd.DataFrame:
    if "split" in frame:
        raise ValueError("prefix input must not override the frozen split")
    mapping = split_mapping[["instance_id", "split"]].drop_duplicates("instance_id")
    if mapping["instance_id"].duplicated().any():
        raise ValueError("split mapping must be unique by instance_id")
    working = frame.merge(mapping, on="instance_id", how="left", validate="many_to_one")
    if working["split"].isna().any():
        raise ValueError("prefix rows are missing frozen split assignments")
    if working.groupby("instance_id")["split"].nunique().gt(1).any():
        raise ValueError("frozen split leaks an instance across partitions")
    return working


def _model_pipeline(
    model_name: str,
    *,
    static_categorical: Sequence[str],
    telemetry: Sequence[str],
    random_state: int,
):
    if model_name not in MODEL_NAMES:
        raise ValueError(f"unsupported extension model: {model_name}")
    if model_name == "combined_logistic":
        return build_logistic_pipeline(
            numeric_features=telemetry,
            categorical_features=static_categorical,
            random_state=random_state,
        )
    return build_hist_gradient_boosting_pipeline(
        numeric_features=telemetry,
        categorical_features=static_categorical,
        random_state=random_state,
    )


def fit_extension_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    model_name: str,
    static_categorical: Sequence[str],
    telemetry: Sequence[str],
    cv_folds: int,
    random_state: int,
    calibration_method: str,
    tune: bool = True,
):
    """Fit on train only, then calibrate on disjoint validation rows."""
    features = [*static_categorical, *telemetry]
    model = _model_pipeline(
        model_name,
        static_categorical=static_categorical,
        telemetry=telemetry,
        random_state=random_state,
    )
    if tune:
        grids = {
            "combined_logistic": {"classifier__C": [0.1, 1.0, 10.0]},
            "hist_gradient_boosting": {
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_leaf_nodes": [15, 31],
                "classifier__l2_regularization": [0.0, 1.0],
            },
        }
        search = GridSearchCV(
            model,
            grids[model_name],
            scoring="neg_brier_score",
            cv=StratifiedGroupKFold(
                n_splits=cv_folds, shuffle=True, random_state=random_state
            ),
            n_jobs=1,
            refit=True,
            return_train_score=False,
        )
        search.fit(train[features], train["resolved"], groups=train["instance_id"])
        fitted = search.best_estimator_
        cv_results = pd.DataFrame(search.cv_results_)
    else:
        fitted = model.fit(train[features], train["resolved"])
        cv_results = pd.DataFrame()
    calibrated = calibrate_fitted_classifier(
        fitted,
        validation[features],
        validation["resolved"],
        method=calibration_method,
    )
    return calibrated, cv_results


def evaluate_extension_model(
    calibrated,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    features: Sequence[str],
    target_fprs: Sequence[float],
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame, dict[str, float]]:
    validation_failure = 1.0 - calibrated.predict_proba(validation[list(features)])[:, 1]
    thresholds = select_failure_thresholds(
        validation["resolved"], validation_failure, target_fprs=target_fprs
    )
    p_success = calibrated.predict_proba(test[list(features)])[:, 1]
    metrics = classification_metrics(test["resolved"], p_success)
    for target_fpr, threshold in thresholds.items():
        warning = failure_warning_metrics(test["resolved"], 1.0 - p_success, threshold)
        metrics.update({f"fpr_{target_fpr:g}_{key}": value for key, value in warning.items()})
    identity = [
        column
        for column in (
            "trajectory_id",
            "instance_id",
            "domain",
            "model_family",
            "scaffold",
            "language",
            "resolved",
        )
        if column in test
    ]
    predictions = test[identity].assign(p_success=p_success, p_failure=1.0 - p_success)
    bins = reliability_data(test["resolved"], p_success, n_bins=10, strategy="uniform")
    return metrics, predictions, bins, {str(key): value for key, value in thresholds.items()}


def safe_slug(*parts: object) -> str:
    return "-".join(
        re.sub(r"[^a-z0-9]+", "-", str(part).lower()).strip("-") for part in parts
    )


def run_model_unit(
    run_dir: Path,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    model_name: str,
    telemetry: Sequence[str],
    metadata: Mapping[str, object],
    cv_folds: int,
    random_state: int,
    calibration_method: str,
    target_fprs: Sequence[float],
    tune: bool,
    config_path: Path = DEFAULT_COMPLETION_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run or load one resumable extension fit."""
    marker = run_dir / "completion.json"
    output_paths = {
        "metrics": run_dir / "metrics.csv",
        "predictions": run_dir / "predictions.parquet",
        "calibration": run_dir / "calibration_bins.csv",
        "cv": run_dir / "cv_results.csv",
        "thresholds": run_dir / "thresholds.json",
        "model": run_dir / "fitted.joblib",
    }
    if marker.exists():
        return (
            pd.read_csv(output_paths["metrics"]),
            pd.read_parquet(output_paths["predictions"]),
            pd.read_csv(output_paths["calibration"]),
            pd.read_csv(output_paths["cv"]),
        )
    if train["resolved"].nunique() < 2 or validation["resolved"].nunique() < 2:
        raise ValueError(f"extension unit lacks both classes in train/calibration: {run_dir.name}")
    if test["resolved"].nunique() < 2:
        raise ValueError(f"extension unit lacks both test classes: {run_dir.name}")

    static = [column for column in STATIC_CATEGORICAL if column in train]
    features = [*static, *telemetry]
    calibrated, cv_results = fit_extension_model(
        train,
        validation,
        model_name=model_name,
        static_categorical=static,
        telemetry=telemetry,
        cv_folds=cv_folds,
        random_state=random_state,
        calibration_method=calibration_method,
        tune=tune,
    )
    metrics, predictions, bins, thresholds = evaluate_extension_model(
        calibrated,
        validation,
        test,
        features=features,
        target_fprs=target_fprs,
    )
    metric_frame = pd.DataFrame([{**metadata, "model": model_name, "n_test": len(test), **metrics}])
    for frame in (predictions, bins, cv_results):
        for key, value in reversed(list(metadata.items())):
            frame.insert(0, key, value)
        frame.insert(len(metadata), "model", model_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(metric_frame, output_paths["metrics"])
    atomic_parquet(predictions, output_paths["predictions"])
    atomic_csv(bins, output_paths["calibration"])
    atomic_csv(cv_results, output_paths["cv"])
    atomic_json(output_paths["thresholds"], thresholds)
    atomic_joblib(calibrated, output_paths["model"])
    finish_stage(
        marker,
        stage="model_extension_unit",
        outputs=list(output_paths.values()),
        config_path=config_path,
        details={"core_models_modified": False, "tuned": tune, **dict(metadata)},
    )
    return metric_frame, predictions, bins, cv_results
