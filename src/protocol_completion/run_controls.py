"""Run required grouped-label, hash, future-mutation, and leakage-oracle controls."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.permutation import permute_grouped_labels
from src.features.build_prefix_features import build_prefix_features
from src.protocol_completion.common import (
    DEFAULT_COMPLETION_CONFIG,
    DEFAULT_OUTPUT_ROOT,
    atomic_csv,
    atomic_joblib,
    atomic_json,
    atomic_parquet,
    finish_stage,
    frozen_paths,
    load_completion_config,
    prepare_stage,
    require_paths,
)
from src.protocol_completion.model_extensions import (
    STATIC_CATEGORICAL,
    attach_frozen_split,
    evaluate_extension_model,
    fit_extension_model,
    registered_telemetry,
)
from src.runtime import DEFAULT_CONFIG, ROOT, load_config


def arbitrary_hash_feature(values: pd.Series) -> pd.Series:
    """Map identifiers to a deterministic uniform scalar without Python hash salt."""
    denominator = float(2**64 - 1)
    return values.astype(str).map(
        lambda value: int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)
        / denominator
    )


def future_mutation_fixture_control(checkpoint: int) -> dict[str, object]:
    """Exercise the repository prefix invariant without rerunning frozen extraction."""
    pattern = ["READ_FILE", "EDIT_FILE", "RUN_TEST", "EDIT_FILE", "RUN_TEST", "SEARCH"]
    actions = [pattern[index % len(pattern)] for index in range(max(checkpoint + 2, 6))]
    events = pd.DataFrame(
        {
            "trajectory_id": ["future-mutation-control"] * len(actions),
            "event_idx": np.arange(1, len(actions) + 1),
            "action_family": actions,
            "result_status": ["SUCCESS"] * len(actions),
            "output_chars": np.arange(10, 10 + len(actions)),
            "file_path": ["a.py" if action in {"READ_FILE", "EDIT_FILE"} else pd.NA for action in actions],
        }
    )
    mutated = events.copy()
    future = mutated["event_idx"] > checkpoint
    mutated.loc[future, "action_family"] = "DELETE_FILE"
    mutated.loc[future, "result_status"] = "TIMEOUT"
    mutated.loc[future, "output_chars"] = 9_999_999
    mutated.loc[future, "file_path"] = "future-secret.py"
    original_features = build_prefix_features(events, checkpoints=[checkpoint])
    mutated_features = build_prefix_features(mutated, checkpoints=[checkpoint])
    equal = original_features.equals(mutated_features)
    return {
        "status": "complete" if equal else "failed",
        "checkpoint": checkpoint,
        "invariant_holds": equal,
        "source": "deterministic_repository_fixture",
        "frozen_feature_extraction_rerun": False,
        "mutated_future_rows": int(future.sum()),
    }


def _fit_control(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    control: str,
    telemetry: Sequence[str],
    static_categorical: Sequence[str],
    cv_folds: int,
    random_state: int,
    calibration_method: str,
    target_fprs: Sequence[float],
    tune: bool,
):
    calibrated, cv_results = fit_extension_model(
        train,
        validation,
        model_name="combined_logistic",
        static_categorical=static_categorical,
        telemetry=telemetry,
        cv_folds=cv_folds,
        random_state=random_state,
        calibration_method=calibration_method,
        tune=tune,
    )
    features = [*static_categorical, *telemetry]
    metrics, predictions, _, thresholds = evaluate_extension_model(
        calibrated,
        validation,
        test,
        features=features,
        target_fprs=target_fprs,
    )
    predictions.insert(0, "control", control)
    return calibrated, metrics, predictions, cv_results, thresholds


def run_negative_controls(
    working: pd.DataFrame,
    trajectory_index: pd.DataFrame,
    stage_dir: Path,
    *,
    telemetry: Sequence[str],
    checkpoint: int,
    cv_folds: int,
    random_state: int,
    calibration_method: str,
    target_fprs: Sequence[float],
    tune: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit three bounded diagnostic controls at the pre-specified main checkpoint."""
    risk_set = working[working["checkpoint"] == checkpoint].copy()
    index_columns = [
        column
        for column in (
            "trajectory_id",
            "n_events_total",
            "reference_patch_files",
            "reference_patch_lines",
        )
        if column in trajectory_index
    ]
    risk_set = risk_set.merge(
        trajectory_index[index_columns].drop_duplicates("trajectory_id"),
        on="trajectory_id",
        how="left",
        validate="many_to_one",
    )
    train = risk_set[risk_set["split"] == "train"].copy()
    validation = risk_set[risk_set["split"] == "validation"].copy()
    test = risk_set[risk_set["split"] == "test"].copy()
    static = [column for column in STATIC_CATEGORICAL if column in risk_set]
    results = []
    prediction_frames = []
    cv_frames = []

    permuted_train = permute_grouped_labels(
        train, random_state=random_state, label_column="resolved", group_column="instance_id"
    )
    fitted, metrics, predictions, cv, thresholds = _fit_control(
        permuted_train,
        validation,
        test,
        control="grouped_label_permutation",
        telemetry=telemetry,
        static_categorical=static,
        cv_folds=cv_folds,
        random_state=random_state,
        calibration_method=calibration_method,
        target_fprs=target_fprs,
        tune=tune,
    )
    results.append(
        {
            "control": "grouped_label_permutation",
            "checkpoint": checkpoint,
            "deployable": False,
            "expected_behavior": "chance_discrimination",
            **metrics,
        }
    )
    prediction_frames.append(predictions)
    cv_frames.append(cv.assign(control="grouped_label_permutation"))
    atomic_joblib(fitted, stage_dir / "fitted" / "grouped_label_permutation.joblib")
    atomic_json(stage_dir / "fitted" / "grouped_label_permutation_thresholds.json", thresholds)

    for frame in (train, validation, test):
        frame["arbitrary_hash"] = arbitrary_hash_feature(frame["trajectory_id"])
    fitted, metrics, predictions, cv, thresholds = _fit_control(
        train,
        validation,
        test,
        control="arbitrary_hash",
        telemetry=["arbitrary_hash"],
        static_categorical=[],
        cv_folds=cv_folds,
        random_state=random_state,
        calibration_method=calibration_method,
        target_fprs=target_fprs,
        tune=tune,
    )
    results.append(
        {
            "control": "arbitrary_hash",
            "checkpoint": checkpoint,
            "deployable": False,
            "expected_behavior": "chance_discrimination",
            **metrics,
        }
    )
    prediction_frames.append(predictions)
    cv_frames.append(cv.assign(control="arbitrary_hash"))
    atomic_joblib(fitted, stage_dir / "fitted" / "arbitrary_hash.joblib")
    atomic_json(stage_dir / "fitted" / "arbitrary_hash_thresholds.json", thresholds)

    oracle_features = [
        column
        for column in ("n_events_total", "reference_patch_files", "reference_patch_lines")
        if column in risk_set and risk_set[column].notna().any()
    ]
    if not oracle_features:
        results.append(
            {
                "control": "diagnostic_leakage_oracle",
                "checkpoint": checkpoint,
                "deployable": False,
                "expected_behavior": "better_than_online_controls",
                "status": "skipped",
                "reason": "oracle fields unavailable",
            }
        )
    else:
        fitted, metrics, predictions, cv, thresholds = _fit_control(
            train,
            validation,
            test,
            control="diagnostic_leakage_oracle",
            telemetry=oracle_features,
            static_categorical=[],
            cv_folds=cv_folds,
            random_state=random_state,
            calibration_method=calibration_method,
            target_fprs=target_fprs,
            tune=tune,
        )
        results.append(
            {
                "control": "diagnostic_leakage_oracle",
                "checkpoint": checkpoint,
                "deployable": False,
                "expected_behavior": "better_than_online_controls",
                "oracle_features": ";".join(oracle_features),
                "status": "complete",
                "reason": "",
                **metrics,
            }
        )
        prediction_frames.append(predictions)
        cv_frames.append(cv.assign(control="diagnostic_leakage_oracle"))
        atomic_joblib(fitted, stage_dir / "fitted" / "diagnostic_leakage_oracle.joblib")
        atomic_json(stage_dir / "fitted" / "diagnostic_leakage_oracle_thresholds.json", thresholds)

    return (
        pd.DataFrame(results),
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(cv_frames, ignore_index=True) if any(not frame.empty for frame in cv_frames) else pd.DataFrame(),
    )


def run_controls_stage(
    input_root: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    completion_config_path: Path = DEFAULT_COMPLETION_CONFIG,
    experiment_config_path: Path = DEFAULT_CONFIG,
    features_config_path: Path = ROOT / "config" / "features.yaml",
) -> dict[str, object]:
    paths = frozen_paths(input_root)
    require_paths(paths, ["prefix_features", "trajectory_index", "split_mapping", "core_marker"])
    stage_dir, marker = prepare_stage(output_root, "controls")
    completion = load_completion_config(completion_config_path)
    experiment = load_config(experiment_config_path)
    prefix = pd.read_parquet(paths["prefix_features"])
    working = attach_frozen_split(prefix, pd.read_parquet(paths["split_mapping"]))
    telemetry = registered_telemetry(features_config_path, working)
    extension = completion["model_extensions"]
    metrics, predictions, cv_results = run_negative_controls(
        working,
        pd.read_parquet(paths["trajectory_index"]),
        stage_dir,
        telemetry=telemetry,
        checkpoint=int(completion["main_checkpoint"]),
        cv_folds=int(extension["cv_folds"]),
        random_state=int(extension["seed"]),
        calibration_method=experiment["calibration"]["primary_method"],
        target_fprs=experiment["calibration"]["operating_fpr"],
        tune=True,
    )
    mutation = future_mutation_fixture_control(int(completion["main_checkpoint"]))
    outputs = {
        "negative_controls.csv": metrics,
        "control_predictions.parquet": predictions,
        "cv_results.csv": cv_results,
    }
    output_paths = []
    for name, frame in outputs.items():
        path = stage_dir / name
        if path.suffix == ".parquet":
            atomic_parquet(frame, path)
        else:
            atomic_csv(frame, path)
        output_paths.append(path)
    mutation_path = stage_dir / "future_mutation.json"
    atomic_json(mutation_path, mutation)
    output_paths.append(mutation_path)
    return finish_stage(
        marker,
        stage="controls",
        outputs=output_paths,
        config_path=completion_config_path,
        details={"core_models_modified": False, "future_mutation_invariant": mutation["invariant_holds"]},
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--completion-config", type=Path, default=DEFAULT_COMPLETION_CONFIG)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_controls_stage(
        args.input_root, args.output_root, completion_config_path=args.completion_config
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
