"""Fit separate M3/M4 leave-one-feature-family-out protocol extensions."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.protocol_completion.common import (
    DEFAULT_COMPLETION_CONFIG,
    DEFAULT_OUTPUT_ROOT,
    atomic_csv,
    atomic_parquet,
    finish_stage,
    frozen_paths,
    load_completion_config,
    prepare_stage,
    require_paths,
)
from src.protocol_completion.model_extensions import (
    MODEL_NAMES,
    attach_frozen_split,
    registered_telemetry,
    run_model_unit,
    safe_slug,
)
from src.runtime import DEFAULT_CONFIG, ROOT, load_config


PRIMARY_METRICS = ("roc_auc", "failure_pr_auc", "brier", "log_loss")


def run_ablation_experiments(
    working: pd.DataFrame,
    stage_dir: Path,
    *,
    telemetry: Sequence[str],
    feature_families: Mapping[str, Sequence[str]],
    model_names: Sequence[str] = MODEL_NAMES,
    cv_folds: int = 3,
    random_state: int = 131313,
    calibration_method: str = "sigmoid",
    target_fprs: Sequence[float] = (0.05, 0.10),
    tune: bool = True,
    config_path: Path = DEFAULT_COMPLETION_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full references and every available leave-family-out fit."""
    metric_frames = []
    prediction_frames = []
    calibration_frames = []
    cv_frames = []
    declared = [("__FULL__", ())]
    skipped = []
    for family, columns in feature_families.items():
        available = tuple(column for column in columns if column in telemetry)
        if not columns:
            skipped.append((family, "no_registered_features"))
        elif not available:
            skipped.append((family, "registered_features_unavailable"))
        else:
            declared.append((family, available))

    for checkpoint in sorted(working["checkpoint"].unique()):
        risk_set = working[working["checkpoint"] == checkpoint]
        train = risk_set[risk_set["split"] == "train"]
        validation = risk_set[risk_set["split"] == "validation"]
        test = risk_set[risk_set["split"] == "test"]
        for family, removed in declared:
            retained = [feature for feature in telemetry if feature not in removed]
            for model_name in model_names:
                metadata = {
                    "ablation_family": family,
                    "removed_features": ";".join(removed),
                    "status": "complete",
                    "reason": "",
                    "checkpoint": int(checkpoint),
                }
                run_dir = stage_dir / "runs" / safe_slug(f"K{checkpoint}", model_name, family)
                metrics, predictions, bins, cv_results = run_model_unit(
                    run_dir,
                    train,
                    validation,
                    test,
                    model_name=model_name,
                    telemetry=retained,
                    metadata=metadata,
                    cv_folds=cv_folds,
                    random_state=random_state,
                    calibration_method=calibration_method,
                    target_fprs=target_fprs,
                    tune=tune,
                    config_path=config_path,
                )
                metric_frames.append(metrics)
                prediction_frames.append(predictions)
                calibration_frames.append(bins)
                if not cv_results.empty:
                    cv_frames.append(cv_results)
        for family, reason in skipped:
            for model_name in model_names:
                metric_frames.append(
                    pd.DataFrame(
                        [
                            {
                                "checkpoint": int(checkpoint),
                                "model": model_name,
                                "ablation_family": family,
                                "removed_features": "",
                                "status": "skipped",
                                "reason": reason,
                                "n_test": int(len(test)),
                            }
                        ]
                    )
                )

    metrics = pd.concat(metric_frames, ignore_index=True)
    reference = metrics[metrics["ablation_family"] == "__FULL__"]
    reference_columns = ["checkpoint", "model", *PRIMARY_METRICS]
    renamed = reference[reference_columns].rename(
        columns={metric: f"full_{metric}" for metric in PRIMARY_METRICS}
    )
    metrics = metrics.merge(renamed, on=["checkpoint", "model"], how="left", validate="many_to_one")
    for metric in PRIMARY_METRICS:
        metrics[f"difference_from_full_{metric}"] = metrics[metric] - metrics[f"full_{metric}"]
        metrics[f"performance_loss_{metric}"] = (
            metrics[f"full_{metric}"] - metrics[metric]
            if metric in {"roc_auc", "failure_pr_auc"}
            else metrics[metric] - metrics[f"full_{metric}"]
        )
    return (
        metrics,
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(calibration_frames, ignore_index=True),
        pd.concat(cv_frames, ignore_index=True) if cv_frames else pd.DataFrame(),
    )


def run_ablation_stage(
    input_root: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    completion_config_path: Path = DEFAULT_COMPLETION_CONFIG,
    experiment_config_path: Path = DEFAULT_CONFIG,
    features_config_path: Path = ROOT / "config" / "features.yaml",
) -> dict[str, object]:
    paths = frozen_paths(input_root)
    require_paths(paths, ["prefix_features", "split_mapping", "core_marker"])
    stage_dir, marker = prepare_stage(output_root, "ablation")
    completion = load_completion_config(completion_config_path)
    experiment = load_config(experiment_config_path)
    prefix = pd.read_parquet(paths["prefix_features"])
    working = attach_frozen_split(prefix, pd.read_parquet(paths["split_mapping"]))
    telemetry = registered_telemetry(features_config_path, working)
    extension = completion["model_extensions"]
    metrics, predictions, calibration, cv_results = run_ablation_experiments(
        working,
        stage_dir,
        telemetry=telemetry,
        feature_families=completion["feature_families"],
        model_names=extension["models"],
        cv_folds=int(extension["cv_folds"]),
        random_state=int(extension["seed"]),
        calibration_method=experiment["calibration"]["primary_method"],
        target_fprs=experiment["calibration"]["operating_fpr"],
        tune=True,
        config_path=completion_config_path,
    )
    outputs = {
        "ablation_metrics.csv": metrics,
        "ablation_predictions.parquet": predictions,
        "ablation_calibration_bins.csv": calibration,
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
    return finish_stage(
        marker,
        stage="ablation",
        outputs=output_paths,
        config_path=completion_config_path,
        details={
            "core_models_modified": False,
            "n_completed_fits": int(metrics["status"].eq("complete").sum()),
            "n_skipped_unavailable": int(metrics["status"].eq("skipped").sum()),
        },
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--completion-config", type=Path, default=DEFAULT_COMPLETION_CONFIG)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_ablation_stage(
        args.input_root, args.output_root, completion_config_path=args.completion_config
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
