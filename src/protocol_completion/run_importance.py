"""Compute cluster-blocked, feature-family permutation importance for frozen HGB models."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluation.metrics import classification_metrics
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
from src.protocol_completion.model_extensions import (
    STATIC_CATEGORICAL,
    attach_frozen_split,
    registered_telemetry,
)
from src.runtime import ROOT


def permute_family_by_cluster_blocks(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    rng: np.random.Generator,
    group_column: str = "instance_id",
) -> pd.DataFrame:
    """Jointly permute a family across equal-size task blocks."""
    if not columns:
        raise ValueError("at least one family column is required")
    columns = list(columns)
    grouped = [
        frame.index.get_indexer(
            group.sort_values("trajectory_id", kind="stable").index
        )
        for _, group in frame.groupby(group_column, sort=True)
    ]
    by_size: dict[int, list[np.ndarray]] = {}
    for positions in grouped:
        by_size.setdefault(len(positions), []).append(positions)
    source_columns = [frame[column].to_numpy(copy=False) for column in columns]
    permuted_columns = [source.copy() for source in source_columns]
    for blocks in by_size.values():
        donor_order = rng.permutation(len(blocks))
        for recipient, donor_index in zip(blocks, donor_order):
            donor = blocks[int(donor_index)]
            for source, permuted in zip(source_columns, permuted_columns):
                permuted[recipient] = source[donor]
    result = frame.copy()
    for column, permuted in zip(columns, permuted_columns):
        result[column] = permuted
    return result


def grouped_family_permutation_importance(
    fitted,
    test: pd.DataFrame,
    *,
    features: Sequence[str],
    feature_families: Mapping[str, Sequence[str]],
    n_repeats: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure held-out score deterioration after cluster-block family permutation."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive")
    labels = test["resolved"].to_numpy(dtype=int)
    baseline = classification_metrics(
        labels, fitted.predict_proba(test[list(features)])[:, 1]
    )
    raw_rows = []
    availability = []
    for family, declared in feature_families.items():
        columns = [column for column in declared if column in features]
        if not declared:
            availability.append((family, "skipped", "no_registered_features", columns))
            continue
        if not columns:
            availability.append((family, "skipped", "registered_features_unavailable", columns))
            continue
        availability.append((family, "complete", "", columns))
        rng = np.random.default_rng(random_state)
        for repeat in range(n_repeats):
            permuted = permute_family_by_cluster_blocks(test, columns, rng=rng)
            scores = classification_metrics(
                labels, fitted.predict_proba(permuted[list(features)])[:, 1]
            )
            for metric, baseline_value in baseline.items():
                deterioration = (
                    baseline_value - scores[metric]
                    if metric in {"roc_auc", "failure_pr_auc"}
                    else scores[metric] - baseline_value
                )
                raw_rows.append(
                    {
                        "family": family,
                        "features": ";".join(columns),
                        "repeat": repeat,
                        "metric": metric,
                        "baseline_score": baseline_value,
                        "permuted_score": scores[metric],
                        "performance_deterioration": deterioration,
                    }
                )
    raw = pd.DataFrame(raw_rows)
    summaries = []
    for family, status, reason, columns in availability:
        if status == "skipped":
            summaries.append(
                {
                    "family": family,
                    "features": ";".join(columns),
                    "status": status,
                    "reason": reason,
                }
            )
            continue
        for metric, subset in raw[raw["family"] == family].groupby("metric", sort=True):
            values = subset["performance_deterioration"].to_numpy(dtype=float)
            summaries.append(
                {
                    "family": family,
                    "features": ";".join(columns),
                    "metric": metric,
                    "baseline_score": float(subset["baseline_score"].iloc[0]),
                    "importance_mean": float(values.mean()),
                    "importance_std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    "importance_q05": float(np.quantile(values, 0.05)),
                    "importance_q95": float(np.quantile(values, 0.95)),
                    "n_repeats": int(len(values)),
                    "status": status,
                    "reason": reason,
                }
            )
    return pd.DataFrame(summaries), raw


def run_importance_stage(
    input_root: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    completion_config_path: Path = DEFAULT_COMPLETION_CONFIG,
    features_config_path: Path = ROOT / "config" / "features.yaml",
) -> dict[str, object]:
    paths = frozen_paths(input_root)
    require_paths(paths, ["prefix_features", "split_mapping", "core_marker", "models"])
    stage_dir, marker = prepare_stage(output_root, "importance")
    completion = load_completion_config(completion_config_path)
    prefix = pd.read_parquet(paths["prefix_features"])
    working = attach_frozen_split(prefix, pd.read_parquet(paths["split_mapping"]))
    telemetry = registered_telemetry(features_config_path, working)
    static = [column for column in STATIC_CATEGORICAL if column in working]
    features = [*static, *telemetry]
    extension = completion["model_extensions"]
    summary_frames = []
    raw_frames = []
    for checkpoint in sorted(working["checkpoint"].unique()):
        model_path = paths["models"] / "fitted" / f"K{checkpoint}-hist_gradient_boosting.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"missing frozen HGB model: {model_path}")
        fitted = joblib.load(model_path)
        test = working[
            working["checkpoint"].eq(checkpoint) & working["split"].eq("test")
        ].copy()
        summary, raw = grouped_family_permutation_importance(
            fitted,
            test,
            features=features,
            feature_families=completion["feature_families"],
            n_repeats=int(extension["permutation_repeats"]),
            random_state=int(extension["seed"]) + int(checkpoint),
        )
        summary.insert(0, "checkpoint", int(checkpoint))
        raw.insert(0, "checkpoint", int(checkpoint))
        summary_frames.append(summary)
        raw_frames.append(raw)
    summary = pd.concat(summary_frames, ignore_index=True)
    raw = pd.concat(raw_frames, ignore_index=True)
    summary_path = stage_dir / "hgb_grouped_permutation.csv"
    raw_path = stage_dir / "hgb_grouped_permutation_repeats.csv"
    atomic_csv(summary, summary_path)
    atomic_csv(raw, raw_path)
    return finish_stage(
        marker,
        stage="importance",
        outputs=[summary_path, raw_path],
        config_path=completion_config_path,
        details={
            "core_models_refit": False,
            "permutation_unit": "instance_id_equal_size_blocks",
            "n_repeats": int(extension["permutation_repeats"]),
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
    result = run_importance_stage(
        args.input_root, args.output_root, completion_config_path=args.completion_config
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
