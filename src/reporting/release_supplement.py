"""Build post-release evidence tables from frozen protocol-stage outputs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.protocol_completion.evaluation_metrics import (
    paired_cluster_metric_bootstrap,
)
from src.runtime import run_metadata, sha256_file, write_json


HYPOTHESIS_MAP = {
    "context_actions_before_first_edit": ("H1", "positive"),
    "test_count": ("H2", "positive"),
    "test_after_edit": ("H2", "positive"),
    "repeated_bigram_rate": ("H3", "negative"),
    "repeat_edit_same_file_rate": ("H3", "negative"),
    "error_rate": ("H4", "negative"),
    "edit_before_any_read": ("H5", "negative"),
}


def hypothesis_association_summary(
    sensitivities: pd.DataFrame,
    *,
    checkpoint: int = 10,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Summarize seven frozen K=10 coefficients as a post-release Holm family."""
    required = {
        "checkpoint",
        "variant",
        "term",
        "standardized_coefficient",
        "adjusted_odds_ratio",
        "ci_lower",
        "ci_upper",
        "p_value",
        "n_observations",
        "n_clusters",
    }
    missing = sorted(required - set(sensitivities.columns))
    if missing:
        raise KeyError(f"missing association columns: {', '.join(missing)}")

    result = sensitivities[
        (sensitivities["checkpoint"] == checkpoint)
        & (sensitivities["variant"] == "base")
        & sensitivities["term"].isin(HYPOTHESIS_MAP)
    ].copy()
    if result.empty:
        raise ValueError(f"no frozen base associations found at checkpoint {checkpoint}")
    result["holm_p_value"] = multipletests(result["p_value"], method="holm")[1]
    result["hypothesis"] = result["term"].map(
        lambda term: HYPOTHESIS_MAP[str(term)][0]
    )
    result["expected_direction_with_success"] = result["term"].map(
        lambda term: HYPOTHESIS_MAP[str(term)][1]
    )
    result["observed_direction_with_success"] = result[
        "standardized_coefficient"
    ].map(lambda value: "positive" if value > 0 else "negative" if value < 0 else "null")
    matches = (
        result["expected_direction_with_success"]
        == result["observed_direction_with_success"]
    )
    significant = result["holm_p_value"] <= alpha
    result["hypothesis_result"] = "inconclusive"
    result.loc[significant & matches, "hypothesis_result"] = "supports_expected_direction"
    result.loc[significant & ~matches, "hypothesis_result"] = "opposes_expected_direction"
    result["analysis_role"] = "post_release_exploratory_summary"
    result["multiplicity_family"] = (
        f"{len(result)} displayed K={checkpoint} coefficients; "
        "not the original 35-coefficient core family"
    )
    columns = [
        "checkpoint",
        "hypothesis",
        "term",
        "expected_direction_with_success",
        "observed_direction_with_success",
        "hypothesis_result",
        "standardized_coefficient",
        "adjusted_odds_ratio",
        "ci_lower",
        "ci_upper",
        "p_value",
        "holm_p_value",
        "n_observations",
        "n_clusters",
        "analysis_role",
        "multiplicity_family",
    ]
    return result[columns].sort_values(["hypothesis", "term"], ignore_index=True)


def transfer_metric_intervals(
    predictions: pd.DataFrame,
    *,
    checkpoint: int = 10,
    n_resamples: int = 1_000,
    confidence_level: float = 0.95,
    random_state: int = 131313,
) -> pd.DataFrame:
    """Compute task-cluster intervals for each frozen transfer experiment."""
    required = {"experiment", "transfer_kind", "source", "target"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise KeyError(f"missing transfer columns: {', '.join(missing)}")
    checkpoint_predictions = predictions[predictions["checkpoint"] == checkpoint]
    if checkpoint_predictions.empty:
        raise ValueError(f"no transfer predictions found at checkpoint {checkpoint}")

    frames = []
    for experiment, subset in checkpoint_predictions.groupby("experiment", sort=True):
        intervals, _ = paired_cluster_metric_bootstrap(
            subset,
            comparisons=[],
            n_resamples=n_resamples,
            confidence_level=confidence_level,
            random_state=random_state,
        )
        metadata = subset.iloc[0]
        intervals.insert(0, "target", metadata["target"])
        intervals.insert(0, "source", metadata["source"])
        intervals.insert(0, "transfer_kind", metadata["transfer_kind"])
        intervals.insert(0, "experiment", experiment)
        frames.append(intervals)
    return pd.concat(frames, ignore_index=True)


def paired_transfer_kind_differences(
    predictions: pd.DataFrame,
    *,
    checkpoint: int = 10,
    n_resamples: int = 1_000,
    confidence_level: float = 0.95,
    random_state: int = 131313,
) -> pd.DataFrame:
    """Compare transfer kinds on identical target trajectories and cluster draws."""
    required = {"transfer_kind", "model"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise KeyError(f"missing transfer-kind columns: {', '.join(missing)}")
    working = predictions[predictions["checkpoint"] == checkpoint].copy()
    model_classes = sorted(working["model"].astype(str).unique())
    kinds = set(working["transfer_kind"].astype(str))
    expected_kinds = {"held_out_model", "held_out_scaffold", "leave_one_domain_out"}
    if kinds != expected_kinds:
        raise ValueError(
            "transfer-kind comparison requires held-out model, held-out scaffold, "
            "and leave-one-domain-out predictions"
        )
    working["model_class"] = working["model"].astype(str)
    working["model"] = working["model_class"] + "__" + working["transfer_kind"].astype(str)
    comparisons = []
    for model_class in model_classes:
        comparisons.extend(
            [
                (
                    f"{model_class}__held_out_model",
                    f"{model_class}__held_out_scaffold",
                ),
                (
                    f"{model_class}__leave_one_domain_out",
                    f"{model_class}__held_out_scaffold",
                ),
            ]
        )
    _, differences = paired_cluster_metric_bootstrap(
        working,
        comparisons=comparisons,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_state=random_state,
    )
    differences["model_class"] = differences["candidate_model"].str.split("__").str[0]
    differences["reference_transfer_kind"] = differences["reference_model"].str.split("__").str[1]
    differences["candidate_transfer_kind"] = differences["candidate_model"].str.split("__").str[1]
    return differences.drop(columns=["reference_model", "candidate_model"])[
        [
            "checkpoint",
            "model_class",
            "reference_transfer_kind",
            "candidate_transfer_kind",
            "metric",
            "difference_candidate_minus_reference",
            "improvement",
            "ci_lower",
            "ci_upper",
            "n_valid_resamples",
            "n_attempted_resamples",
            "paired_cluster_draws",
        ]
    ]


def build_release_supplement(
    evaluation_dir: Path,
    transfer_dir: Path,
    output_dir: Path,
    *,
    checkpoint: int = 10,
    n_resamples: int = 1_000,
) -> dict[str, object]:
    """Write compact derived evidence while leaving historical markers unchanged."""
    sensitivity_path = evaluation_dir / "inferential_sensitivities.csv"
    prediction_path = transfer_dir / "transfer_predictions.parquet"
    missing = [str(path) for path in (sensitivity_path, prediction_path) if not path.exists()]
    if missing:
        raise FileNotFoundError("missing frozen stage outputs: " + ", ".join(missing))

    output_dir.mkdir(parents=True, exist_ok=True)
    association_path = output_dir / f"hypothesis_associations_K{checkpoint}.csv"
    transfer_path = output_dir / f"transfer_metric_cis_K{checkpoint}.csv"
    transfer_difference_path = output_dir / f"transfer_kind_differences_K{checkpoint}.csv"
    hypothesis_association_summary(
        pd.read_csv(sensitivity_path), checkpoint=checkpoint
    ).to_csv(association_path, index=False)
    transfer_predictions = pd.read_parquet(prediction_path)
    transfer_metric_intervals(
        transfer_predictions,
        checkpoint=checkpoint,
        n_resamples=n_resamples,
    ).to_csv(transfer_path, index=False)
    paired_transfer_kind_differences(
        transfer_predictions,
        checkpoint=checkpoint,
        n_resamples=n_resamples,
    ).to_csv(transfer_difference_path, index=False)

    metadata = run_metadata()
    metadata.update(
        {
            "stage": "release_supplement",
            "frozen_results_modified": False,
            "models_refit": False,
            "checkpoint": checkpoint,
            "bootstrap_resamples": n_resamples,
            "source_outputs": {
                "01_evaluation/inferential_sensitivities.csv": {
                    "bytes": sensitivity_path.stat().st_size,
                    "sha256": sha256_file(sensitivity_path),
                },
                "02_transfer/transfer_predictions.parquet": {
                    "bytes": prediction_path.stat().st_size,
                    "sha256": sha256_file(prediction_path),
                },
            },
            "outputs": {
                association_path.name: {
                    "bytes": association_path.stat().st_size,
                    "sha256": sha256_file(association_path),
                },
                transfer_path.name: {
                    "bytes": transfer_path.stat().st_size,
                    "sha256": sha256_file(transfer_path),
                },
                transfer_difference_path.name: {
                    "bytes": transfer_difference_path.stat().st_size,
                    "sha256": sha256_file(transfer_difference_path),
                },
            },
        }
    )
    write_json(output_dir / "completion.json", metadata)
    return metadata


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=Path("artifacts/protocol_completion/01_evaluation"),
    )
    parser.add_argument(
        "--transfer-dir",
        type=Path,
        default=Path("artifacts/protocol_completion/02_transfer"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/release_supplement"),
    )
    parser.add_argument("--checkpoint", type=int, default=10)
    parser.add_argument("--bootstrap-resamples", type=int, default=1_000)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = build_release_supplement(
        args.evaluation_dir,
        args.transfer_dir,
        args.output_dir,
        checkpoint=args.checkpoint,
        n_resamples=args.bootstrap_resamples,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
