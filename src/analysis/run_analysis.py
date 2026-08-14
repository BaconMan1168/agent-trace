"""Run the pre-specified descriptive and clustered inferential analysis."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import yaml
from statsmodels.stats.multitest import multipletests

from src.analysis.bootstrap import cluster_bootstrap, mean_outcome_contrast
from src.analysis.descriptives import summarize_descriptives
from src.analysis.inference import fit_clustered_glm
from src.runtime import DEFAULT_CONFIG, ROOT, load_config, run_metadata, write_json


def _registry_features(path: Path, frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    with path.open(encoding="utf-8") as handle:
        registry = yaml.safe_load(handle)
    deployable = [
        item["name"]
        for item in registry["features"]
        if item.get("online_safe") and item.get("deployable") and item["name"] in frame
    ]
    confirmatory = [
        item["name"]
        for item in registry["features"]
        if item.get("confirmatory") and item["name"] in frame
    ]
    return deployable, confirmatory


def run_analysis(
    frame: pd.DataFrame,
    output_dir: Path,
    *,
    config_path: Path = DEFAULT_CONFIG,
    features_path: Path = ROOT / "config" / "features.yaml",
) -> dict[str, int]:
    """Save compact result tables without inspecting or tuning on the test split."""
    config = load_config(config_path)
    deployable, confirmatory = _registry_features(features_path, frame)
    if not deployable or not confirmatory:
        raise ValueError("feature registry has no available deployable/confirmatory features")

    output_dir.mkdir(parents=True, exist_ok=True)
    descriptives = summarize_descriptives(frame, deployable)
    descriptives.to_csv(output_dir / "descriptives.csv", index=False)

    inference = fit_clustered_glm(frame, confirmatory)
    inference["holm_p_value"] = multipletests(inference["p_value"], method="holm")[1]
    inference.to_csv(output_dir / "clustered_glm.csv", index=False)

    main_checkpoint = 10 if 10 in set(frame["checkpoint"]) else int(frame["checkpoint"].min())
    checkpoint_frame = frame[frame["checkpoint"] == main_checkpoint]
    bootstrap_rows = []
    for feature in confirmatory:
        result = cluster_bootstrap(
            checkpoint_frame,
            lambda sample, column=feature: mean_outcome_contrast(
                sample, value_column=column
            ),
            n_resamples=config["inference"]["key_effect_bootstrap_reps"],
            random_state=config["split"]["seed"],
        )
        result.insert(0, "feature", feature)
        result.insert(0, "checkpoint", main_checkpoint)
        bootstrap_rows.append(result)
    bootstrap = pd.concat(bootstrap_rows, ignore_index=True)
    bootstrap.to_csv(output_dir / "key_effect_bootstrap.csv", index=False)

    metadata = run_metadata(config_path)
    metadata.update(
        {
            "analysis_rows": int(len(frame)),
            "descriptive_features": deployable,
            "confirmatory_features": confirmatory,
            "bootstrap_checkpoint": main_checkpoint,
        }
    )
    write_json(output_dir / "run_metadata.json", metadata)
    return {
        "descriptive_rows": int(len(descriptives)),
        "inference_rows": int(len(inference)),
        "bootstrap_rows": int(len(bootstrap)),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prefix feature parquet")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/analysis"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--features-config", type=Path, default=ROOT / "config" / "features.yaml")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_analysis(
        pd.read_parquet(args.input),
        args.output_dir,
        config_path=args.config,
        features_path=args.features_config,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

