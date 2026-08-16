"""Fit, calibrate, and evaluate the pre-specified model suite by checkpoint."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from src.evaluation.calibration import (
    calibrate_fitted_classifier,
    failure_warning_metrics,
    select_failure_thresholds,
)
from src.evaluation.metrics import classification_metrics
from src.models.tabular import (
    assert_no_group_leakage,
    build_model_suite,
    grouped_split,
    split_balance_audit,
)
from src.runtime import DEFAULT_CONFIG, ROOT, load_config, run_metadata, write_json


def _telemetry_features(frame: pd.DataFrame, registry_path: Path) -> list[str]:
    with registry_path.open(encoding="utf-8") as handle:
        registry = yaml.safe_load(handle)
    names = [
        feature["name"]
        for feature in registry["features"]
        if feature.get("online_safe") and feature.get("deployable")
    ]
    available = [name for name in names if name in frame]
    missing = sorted(set(names) - set(available))
    if missing:
        raise ValueError(f"registered online features missing from table: {', '.join(missing)}")
    return available


def _split_mapping(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    mapping = frame[[config["split"]["group_column"]]].drop_duplicates()
    split = config["split"]
    mapping = grouped_split(
        mapping,
        group_column=split["group_column"],
        train_size=split["train"],
        validation_size=split["validation"],
        test_size=split["test"],
        random_state=split["seed"],
    )
    assert_no_group_leakage(mapping, group_column=split["group_column"])
    return mapping


def _tune_model(model, name: str, train: pd.DataFrame, features: Sequence[str], groups, cv_folds: int):
    if name == "prevalence":
        return model.fit(train[list(features)], train["resolved"]), pd.DataFrame()
    grids = {
        "static_logistic": {"classifier__C": [0.1, 1.0, 10.0]},
        "telemetry_logistic": {"classifier__C": [0.1, 1.0, 10.0]},
        "combined_logistic": {"classifier__C": [0.1, 1.0, 10.0]},
        "hist_gradient_boosting": {
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_leaf_nodes": [15, 31],
            "classifier__l2_regularization": [0.0, 1.0],
        },
    }
    search = GridSearchCV(
        model,
        grids[name],
        scoring="neg_brier_score",
        cv=StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=131313),
        n_jobs=1,
        refit=True,
        return_train_score=False,
    )
    search.fit(train[list(features)], train["resolved"], groups=groups)
    results = pd.DataFrame(search.cv_results_)
    results.insert(0, "model", name)
    return search.best_estimator_, results


def run_modeling(
    frame: pd.DataFrame,
    output_dir: Path,
    *,
    config_path: Path = DEFAULT_CONFIG,
    features_path: Path = ROOT / "config" / "features.yaml",
    tune: bool = True,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the frozen grouped train/validation/test protocol and save compact outputs."""
    required = {"checkpoint", "instance_id", "resolved"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"prefix table missing required columns: {', '.join(missing)}")
    marker = output_dir / "test_evaluation_complete.json"
    if marker.exists() and not overwrite:
        raise FileExistsError(
            f"test evaluation marker already exists: {marker}; pass overwrite=True deliberately"
        )

    config = load_config(config_path)
    mapping = _split_mapping(frame, config)
    working = frame.merge(
        mapping,
        on=config["split"]["group_column"],
        how="left",
        validate="many_to_one",
    )
    assert_no_group_leakage(working, group_column=config["split"]["group_column"])

    static_categorical = [
        column
        for column in ("model_family", "scaffold", "language", "category")
        if column in working
    ]
    telemetry = _telemetry_features(working, features_path)
    model_features = [*static_categorical, *telemetry]

    first_checkpoint = int(working["checkpoint"].min())
    split_audit = split_balance_audit(
        working[working["checkpoint"] == first_checkpoint],
        group_column=config["split"]["group_column"],
        categorical_columns=("domain", "model_family", "scaffold", "language", "category"),
    )

    metrics_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    cv_frames: list[pd.DataFrame] = []
    thresholds_out: dict[str, dict[str, float]] = {}
    model_dir = output_dir / "fitted"
    model_dir.mkdir(parents=True, exist_ok=True)

    for checkpoint in sorted(working["checkpoint"].unique()):
        risk_set = working[working["checkpoint"] == checkpoint].copy()
        train = risk_set[risk_set["split"] == "train"]
        validation = risk_set[risk_set["split"] == "validation"]
        test = risk_set[risk_set["split"] == "test"]
        if any(part["resolved"].nunique() < 2 for part in (train, validation, test)):
            raise RuntimeError(f"checkpoint {checkpoint} lacks both classes in a data partition")

        models = build_model_suite(
            static_categorical=static_categorical,
            telemetry_numeric=telemetry,
            random_state=config["split"]["seed"],
        )
        for name, base_model in models.items():
            if tune:
                fitted, cv_results = _tune_model(
                    base_model,
                    name,
                    train,
                    model_features,
                    train[config["split"]["group_column"]],
                    config["split"]["cv_folds"],
                )
                if not cv_results.empty:
                    cv_results.insert(0, "checkpoint", checkpoint)
                    cv_frames.append(cv_results)
            else:
                fitted = base_model.fit(train[model_features], train["resolved"])

            calibrated = calibrate_fitted_classifier(
                fitted,
                validation[model_features],
                validation["resolved"],
                method=config["calibration"]["primary_method"],
            )
            validation_failure = 1.0 - calibrated.predict_proba(
                validation[model_features]
            )[:, 1]
            thresholds = select_failure_thresholds(
                validation["resolved"],
                validation_failure,
                target_fprs=config["calibration"]["operating_fpr"],
            )
            thresholds_out[f"K{checkpoint}:{name}"] = {
                str(target): threshold for target, threshold in thresholds.items()
            }

            p_success = calibrated.predict_proba(test[model_features])[:, 1]
            base_metrics = classification_metrics(test["resolved"], p_success)
            metric_row: dict[str, Any] = {
                "checkpoint": int(checkpoint),
                "model": name,
                "n_test": int(len(test)),
                **base_metrics,
            }
            for target_fpr, threshold in thresholds.items():
                warning = failure_warning_metrics(test["resolved"], 1.0 - p_success, threshold)
                metric_row.update(
                    {f"fpr_{target_fpr:g}_{key}": value for key, value in warning.items()}
                )
            metrics_rows.append(metric_row)

            identity_columns = [
                column
                for column in ("trajectory_id", "instance_id", "domain", "resolved")
                if column in test
            ]
            prediction_frames.append(
                test[identity_columns]
                .assign(
                    checkpoint=int(checkpoint),
                    model=name,
                    p_success=p_success,
                    p_failure=1.0 - p_success,
                )
                .copy()
            )
            joblib.dump(calibrated, model_dir / f"K{checkpoint}-{name}.joblib")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    mapping.to_parquet(output_dir / "split_mapping.parquet", index=False)
    split_audit.to_csv(output_dir / "split_balance.csv", index=False)
    if cv_frames:
        pd.concat(cv_frames, ignore_index=True).to_csv(output_dir / "cv_results.csv", index=False)
    write_json(output_dir / "thresholds.json", thresholds_out)
    marker_data = run_metadata(config_path)
    marker_data["evaluated_checkpoints"] = [int(value) for value in sorted(working["checkpoint"].unique())]
    write_json(marker, marker_data)
    return metrics, predictions


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prefix feature parquet")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--features-config", type=Path, default=ROOT / "config" / "features.yaml")
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    metrics, _ = run_modeling(
        pd.read_parquet(args.input),
        args.output_dir,
        config_path=args.config,
        features_path=args.features_config,
        tune=not args.no_tune,
        overwrite=args.overwrite,
    )
    print(json.dumps(metrics.to_dict(orient="records"), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
