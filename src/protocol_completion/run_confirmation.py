"""Run pre-specified interaction, confounding, nonlinear, and optional GEE models."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from statsmodels.stats.multitest import multipletests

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
from src.protocol_completion.confirmation_models import (
    confounding_demonstration,
    fit_gee_sensitivity,
    fit_interaction_model,
    fit_quadratic_sensitivity,
)
from src.runtime import ROOT


def _confirmatory_features(registry_path: Path, frame: pd.DataFrame) -> list[str]:
    with registry_path.open(encoding="utf-8") as handle:
        registry = yaml.safe_load(handle)
    return [
        item["name"]
        for item in registry["features"]
        if item.get("confirmatory") and item["name"] in frame
    ]


def run_confirmation_analyses(
    frame: pd.DataFrame,
    *,
    interactions: Sequence[Sequence[str]],
    nonlinear_features: Sequence[str],
    confirmatory_features: Sequence[str],
    run_gee: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    interaction_frames = [
        fit_interaction_model(frame, str(feature), str(modifier))
        for feature, modifier in interactions
    ]
    interaction_results = pd.concat(interaction_frames, ignore_index=True)
    interaction_results["holm_p_value"] = multipletests(
        interaction_results["p_value"], method="holm"
    )[1]
    confounding = confounding_demonstration(frame, "context_actions_before_first_edit")
    nonlinear = pd.concat(
        [fit_quadratic_sensitivity(frame, feature) for feature in nonlinear_features],
        ignore_index=True,
    )
    if run_gee:
        try:
            gee = fit_gee_sensitivity(frame, confirmatory_features)
        except (ValueError, np.linalg.LinAlgError) as error:
            gee = pd.DataFrame(
                [
                    {
                        "term": feature,
                        "status": "skipped",
                        "reason": str(error),
                    }
                    for feature in confirmatory_features
                ]
            )
    else:
        gee = pd.DataFrame(
            [
                {
                    "term": feature,
                    "status": "skipped",
                    "reason": "disabled by resource decision",
                }
                for feature in confirmatory_features
            ]
        )
    return interaction_results, confounding, nonlinear, gee


def run_confirmation_stage(
    input_root: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    completion_config_path: Path = DEFAULT_COMPLETION_CONFIG,
    features_config_path: Path = ROOT / "config" / "features.yaml",
) -> dict[str, object]:
    paths = frozen_paths(input_root)
    require_paths(paths, ["prefix_features", "trajectory_index", "core_marker"])
    stage_dir, marker = prepare_stage(output_root, "confirmation")
    completion = load_completion_config(completion_config_path)
    prefix = pd.read_parquet(paths["prefix_features"])
    checkpoint = int(completion["main_checkpoint"])
    frame = prefix[prefix["checkpoint"] == checkpoint].copy()
    index = pd.read_parquet(paths["trajectory_index"])
    if "n_events_total" in index and "n_events_total" not in frame:
        frame = frame.merge(
            index[["trajectory_id", "n_events_total"]].drop_duplicates("trajectory_id"),
            on="trajectory_id",
            how="left",
            validate="many_to_one",
        )
    confirmation = completion["confirmation"]
    confirmatory = _confirmatory_features(features_config_path, frame)
    interactions, confounding, nonlinear, gee = run_confirmation_analyses(
        frame,
        interactions=confirmation["interactions"],
        nonlinear_features=confirmation["nonlinear_features"],
        confirmatory_features=confirmatory,
        run_gee=True,
    )
    for result in (interactions, confounding, nonlinear, gee):
        result.insert(0, "checkpoint", checkpoint)
    outputs = {
        "interactions.csv": interactions,
        "confounding.csv": confounding,
        "nonlinearity.csv": nonlinear,
        "gee.csv": gee,
    }
    output_paths = []
    for name, result in outputs.items():
        path = stage_dir / name
        atomic_csv(result, path)
        output_paths.append(path)
    return finish_stage(
        marker,
        stage="confirmation",
        outputs=output_paths,
        config_path=completion_config_path,
        details={
            "core_models_modified": False,
            "main_checkpoint": checkpoint,
            "gee_status": "complete" if gee["status"].eq("complete").all() else "skipped",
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
    result = run_confirmation_stage(
        args.input_root, args.output_root, completion_config_path=args.completion_config
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
