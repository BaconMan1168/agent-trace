"""Run evaluation-only protocol completion from frozen predictions and compact data."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import yaml

from src.protocol_completion.case_analysis import (
    lead_time_and_error_cases,
    unknown_label_audit,
)
from src.protocol_completion.common import (
    DEFAULT_COMPLETION_CONFIG,
    DEFAULT_OUTPUT_ROOT,
    atomic_csv,
    finish_stage,
    frozen_paths,
    load_completion_config,
    prepare_stage,
    require_paths,
)
from src.protocol_completion.evaluation_metrics import (
    calibration_summaries,
    paired_cluster_metric_bootstrap,
    parser_sensitivity_metrics,
    subgroup_metrics,
)
from src.protocol_completion.sensitivities import inferential_sensitivities
from src.runtime import DEFAULT_CONFIG, ROOT, load_config


def _confirmatory_features(path: Path, frame: pd.DataFrame) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        registry = yaml.safe_load(handle)
    return [
        item["name"]
        for item in registry["features"]
        if item.get("confirmatory") and item["name"] in frame
    ]


def run_evaluation_stage(
    input_root: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    completion_config_path: Path = DEFAULT_COMPLETION_CONFIG,
    experiment_config_path: Path = DEFAULT_CONFIG,
    features_config_path: Path = ROOT / "config" / "features.yaml",
) -> dict[str, object]:
    """Write Stage 01 outputs without fitting or altering any frozen core model."""
    paths = frozen_paths(input_root)
    require_paths(
        paths,
        [
            "prefix_features",
            "trajectory_index",
            "events",
            "sample_marginals",
            "model_predictions",
            "thresholds",
            "core_marker",
        ],
    )
    stage_dir, marker = prepare_stage(output_root, "evaluation")
    completion = load_completion_config(completion_config_path)
    experiment = load_config(experiment_config_path)

    predictions = pd.read_parquet(paths["model_predictions"])
    prefix_features = pd.read_parquet(paths["prefix_features"])
    trajectory_index = pd.read_parquet(paths["trajectory_index"])
    events = pd.read_parquet(paths["events"])
    sample_marginals = pd.read_csv(paths["sample_marginals"])
    with paths["thresholds"].open(encoding="utf-8") as handle:
        thresholds = json.load(handle)

    bootstrap_config = completion["bootstrap"]
    comparisons = [
        (item["reference"], item["candidate"])
        for item in bootstrap_config["comparisons"]
    ]
    metric_bootstrap, difference_bootstrap = paired_cluster_metric_bootstrap(
        predictions,
        comparisons=comparisons,
        n_resamples=int(bootstrap_config["metric_resamples"]),
        confidence_level=float(bootstrap_config["confidence_level"]),
        random_state=int(bootstrap_config["seed"]),
    )
    calibration_config = completion["calibration"]
    calibration, calibration_bins = calibration_summaries(
        predictions,
        n_bins=int(calibration_config["bins"]),
        strategy=str(calibration_config["strategy"]),
        probability_clip=float(calibration_config["probability_clip"]),
    )
    subgroup_config = completion["subgroups"]
    subgroups = subgroup_metrics(
        predictions,
        prefix_features,
        subgroup_columns=subgroup_config["columns"],
        minimum_rows=int(subgroup_config["minimum_rows"]),
        minimum_clusters=int(subgroup_config["minimum_clusters"]),
    )
    parser = parser_sensitivity_metrics(predictions, trajectory_index)
    confirmatory = _confirmatory_features(features_config_path, prefix_features)
    sensitivities = inferential_sensitivities(
        prefix_features,
        trajectory_index,
        events,
        confirmatory,
        checkpoint=int(completion["main_checkpoint"]),
        tail_quantiles=tuple(completion["confirmation"]["output_tail_quantiles"]),
    )
    case_config = completion["error_cases"]
    lead_time, error_cases, timelines = lead_time_and_error_cases(
        predictions,
        trajectory_index,
        events,
        thresholds,
        target_fprs=case_config["operating_fprs"],
        maximum_per_cell=int(case_config["maximum_per_cell"]),
    )
    unknown = unknown_label_audit(
        sample_marginals,
        trajectory_index,
        experiment["dataset"]["domains"],
    )

    outputs_and_frames = {
        "metric_bootstrap.csv": metric_bootstrap,
        "model_difference_bootstrap.csv": difference_bootstrap,
        "calibration_summary.csv": calibration,
        "calibration_bins.csv": calibration_bins,
        "subgroup_metrics.csv": subgroups,
        "parser_sensitivity.csv": parser,
        "inferential_sensitivities.csv": sensitivities,
        "lead_time_summary.csv": lead_time,
        "error_cases.csv": error_cases,
        "error_case_timelines.csv": timelines,
        "unknown_label_audit.csv": unknown,
    }
    outputs = []
    for name, frame in outputs_and_frames.items():
        path = stage_dir / name
        atomic_csv(frame, path)
        outputs.append(path)
    return finish_stage(
        marker,
        stage="evaluation",
        outputs=outputs,
        config_path=completion_config_path,
        details={
            "core_models_refit": False,
            "bootstrap_resamples": int(bootstrap_config["metric_resamples"]),
            "assistant_character_lead_time": "skipped_not_persisted",
            "unknown_covariate_comparison": "skipped_not_persisted",
            "rows": {name: int(len(frame)) for name, frame in outputs_and_frames.items()},
        },
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--completion-config", type=Path, default=DEFAULT_COMPLETION_CONFIG)
    parser.add_argument("--experiment-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--features-config", type=Path, default=ROOT / "config" / "features.yaml")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_evaluation_stage(
        args.input_root,
        args.output_root,
        completion_config_path=args.completion_config,
        experiment_config_path=args.experiment_config,
        features_config_path=args.features_config,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
