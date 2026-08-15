"""Fit true held-out-model, held-out-scaffold, and held-out-domain extensions."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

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


def transfer_definitions(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Declare both directions for model/scaffold and four leave-one-domain-out tests."""
    definitions = []
    for kind, column in (("held_out_model", "model_family"), ("held_out_scaffold", "scaffold")):
        values = sorted(frame[column].dropna().astype(str).unique())
        if len(values) != 2:
            raise ValueError(f"{kind} requires exactly two {column} values")
        for target in values:
            source = next(value for value in values if value != target)
            definitions.append(
                {
                    "experiment": safe_slug(kind, source, "to", target),
                    "transfer_kind": kind,
                    "column": column,
                    "source_values": (source,),
                    "target_value": target,
                }
            )
    domains = sorted(frame["domain"].dropna().astype(str).unique())
    if len(domains) != 4:
        raise ValueError("leave-one-domain-out transfer requires exactly four domains")
    for target in domains:
        definitions.append(
            {
                "experiment": safe_slug("leave_one_domain_out", target),
                "transfer_kind": "leave_one_domain_out",
                "column": "domain",
                "source_values": tuple(value for value in domains if value != target),
                "target_value": target,
            }
        )
    return definitions


def run_transfer_experiments(
    working: pd.DataFrame,
    stage_dir: Path,
    *,
    telemetry: Sequence[str],
    definitions: Sequence[dict[str, object]],
    model_names: Sequence[str] = MODEL_NAMES,
    cv_folds: int = 3,
    random_state: int = 131313,
    calibration_method: str = "sigmoid",
    target_fprs: Sequence[float] = (0.05, 0.10),
    tune: bool = True,
    config_path: Path = DEFAULT_COMPLETION_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_frames = []
    prediction_frames = []
    calibration_frames = []
    cv_frames = []
    for definition in definitions:
        column = str(definition["column"])
        source_values = set(definition["source_values"])
        target_value = str(definition["target_value"])
        for checkpoint in sorted(working["checkpoint"].unique()):
            risk_set = working[working["checkpoint"] == checkpoint]
            source = risk_set[column].astype(str).isin(source_values)
            target = risk_set[column].astype(str) == target_value
            train = risk_set[source & risk_set["split"].eq("train")]
            validation = risk_set[source & risk_set["split"].eq("validation")]
            test = risk_set[target & risk_set["split"].eq("test")]
            metadata = {
                "experiment": definition["experiment"],
                "transfer_kind": definition["transfer_kind"],
                "source": ";".join(sorted(source_values)),
                "target": target_value,
                "checkpoint": int(checkpoint),
            }
            for model_name in model_names:
                run_dir = stage_dir / "runs" / safe_slug(
                    definition["experiment"], f"K{checkpoint}", model_name
                )
                metrics, predictions, bins, cv_results = run_model_unit(
                    run_dir,
                    train,
                    validation,
                    test,
                    model_name=model_name,
                    telemetry=telemetry,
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
    return (
        pd.concat(metric_frames, ignore_index=True),
        pd.concat(prediction_frames, ignore_index=True),
        pd.concat(calibration_frames, ignore_index=True),
        pd.concat(cv_frames, ignore_index=True) if cv_frames else pd.DataFrame(),
    )


def run_transfer_stage(
    input_root: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    completion_config_path: Path = DEFAULT_COMPLETION_CONFIG,
    experiment_config_path: Path = DEFAULT_CONFIG,
    features_config_path: Path = ROOT / "config" / "features.yaml",
) -> dict[str, object]:
    paths = frozen_paths(input_root)
    require_paths(paths, ["prefix_features", "split_mapping", "core_marker"])
    stage_dir, marker = prepare_stage(output_root, "transfer")
    completion = load_completion_config(completion_config_path)
    experiment = load_config(experiment_config_path)
    prefix = pd.read_parquet(paths["prefix_features"])
    split = pd.read_parquet(paths["split_mapping"])
    working = attach_frozen_split(prefix, split)
    telemetry = registered_telemetry(features_config_path, working)
    extension = completion["model_extensions"]
    metrics, predictions, calibration, cv_results = run_transfer_experiments(
        working,
        stage_dir,
        telemetry=telemetry,
        definitions=transfer_definitions(working),
        model_names=extension["models"],
        cv_folds=int(extension["cv_folds"]),
        random_state=int(extension["seed"]),
        calibration_method=experiment["calibration"]["primary_method"],
        target_fprs=experiment["calibration"]["operating_fpr"],
        tune=True,
        config_path=completion_config_path,
    )
    outputs = {
        "transfer_metrics.csv": metrics,
        "transfer_predictions.parquet": predictions,
        "transfer_calibration_bins.csv": calibration,
        "cv_results.csv": cv_results,
    }
    paths_out = []
    for name, frame in outputs.items():
        path = stage_dir / name
        if path.suffix == ".parquet":
            atomic_parquet(frame, path)
        else:
            atomic_csv(frame, path)
        paths_out.append(path)
    return finish_stage(
        marker,
        stage="transfer",
        outputs=paths_out,
        config_path=completion_config_path,
        details={
            "core_models_modified": False,
            "n_experiments": int(metrics["experiment"].nunique()),
            "n_fits": int(len(metrics)),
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
    result = run_transfer_stage(
        args.input_root, args.output_root, completion_config_path=args.completion_config
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
