"""Cluster bootstrap utilities and a mean-contrast CLI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd


Statistic = Callable[[pd.DataFrame], float | Mapping[str, float] | pd.Series]


def _named_statistic(value: float | Mapping[str, float] | pd.Series) -> pd.Series:
    if np.isscalar(value):
        return pd.Series({"statistic": float(value)}, dtype=float)
    return pd.Series(value, dtype=float).sort_index()


def cluster_bootstrap(
    frame: pd.DataFrame,
    statistic: Statistic,
    *,
    cluster_column: str = "instance_id",
    n_resamples: int = 1_000,
    confidence_level: float = 0.95,
    random_state: int = 131313,
) -> pd.DataFrame:
    """Bootstrap whole clusters and return percentile intervals for named statistics."""
    if cluster_column not in frame:
        raise KeyError(f"Missing cluster column: {cluster_column}")
    if frame[cluster_column].isna().any():
        raise ValueError(f"{cluster_column} cannot contain missing values")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    point = _named_statistic(statistic(frame))
    clusters = frame[cluster_column].drop_duplicates().tolist()
    if not clusters:
        raise ValueError("At least one cluster is required")
    rows_by_cluster = {
        cluster: group for cluster, group in frame.groupby(cluster_column, sort=False)
    }
    rng = np.random.default_rng(random_state)
    samples = np.empty((n_resamples, len(point)), dtype=float)
    for replicate in range(n_resamples):
        sampled = rng.integers(0, len(clusters), size=len(clusters))
        pieces = []
        for bootstrap_cluster, sampled_index in enumerate(sampled):
            piece = rows_by_cluster[clusters[int(sampled_index)]].copy()
            piece[cluster_column] = bootstrap_cluster
            pieces.append(piece)
        value = _named_statistic(statistic(pd.concat(pieces, ignore_index=True)))
        if not value.index.equals(point.index):
            raise ValueError("Statistic names changed across bootstrap resamples")
        samples[replicate] = value.to_numpy()

    alpha = (1.0 - confidence_level) / 2.0
    return pd.DataFrame(
        {
            "term": point.index,
            "estimate": point.to_numpy(),
            "bootstrap_mean": samples.mean(axis=0),
            "bootstrap_standard_error": samples.std(axis=0, ddof=1) if n_resamples > 1 else np.nan,
            "ci_lower": np.quantile(samples, alpha, axis=0),
            "ci_upper": np.quantile(samples, 1.0 - alpha, axis=0),
            "n_resamples": n_resamples,
        }
    )


def cluster_bootstrap_mean_outcome_contrasts(
    frame: pd.DataFrame,
    value_columns: Sequence[str],
    *,
    outcome_column: str = "resolved",
    cluster_column: str = "instance_id",
    n_resamples: int = 1_000,
    confidence_level: float = 0.95,
    random_state: int = 131313,
) -> pd.DataFrame:
    """Bootstrap clustered mean outcome contrasts from sufficient statistics."""
    value_columns = tuple(value_columns)
    required = {cluster_column, outcome_column, *value_columns}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    if not value_columns:
        raise ValueError("At least one value column is required")
    if frame[cluster_column].isna().any():
        raise ValueError(f"{cluster_column} cannot contain missing values")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    outcome = pd.to_numeric(frame[outcome_column], errors="coerce")
    if outcome.isna().any() or not set(outcome.unique()).issubset({0, 1}):
        raise ValueError(f"{outcome_column} must be binary (0/1)")
    if outcome.nunique() != 2:
        raise ValueError(f"{outcome_column} must contain both outcome classes")

    cluster_codes, clusters = pd.factorize(frame[cluster_column], sort=False)
    n_clusters = len(clusters)
    if n_clusters == 0:
        raise ValueError("At least one cluster is required")

    values = (
        frame.loc[:, value_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float, na_value=np.nan)
    )
    observed = ~np.isnan(values)
    cluster_outcome_codes = cluster_codes * 2 + outcome.to_numpy(dtype=np.int64)

    shape = (n_clusters * 2, len(value_columns))
    sums = np.zeros(shape, dtype=float)
    counts = np.zeros(shape, dtype=np.int64)
    row_counts = np.zeros(n_clusters * 2, dtype=np.int64)
    np.add.at(sums, cluster_outcome_codes, np.where(observed, values, 0.0))
    np.add.at(counts, cluster_outcome_codes, observed)
    np.add.at(row_counts, cluster_outcome_codes, 1)
    sums = sums.reshape(n_clusters, 2, len(value_columns))
    counts = counts.reshape(n_clusters, 2, len(value_columns))
    row_counts = row_counts.reshape(n_clusters, 2)

    total_sums = sums.sum(axis=0)
    total_counts = counts.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        estimate = total_sums[1] / total_counts[1] - total_sums[0] / total_counts[0]

    rng = np.random.default_rng(random_state)
    samples = np.empty((n_resamples, len(value_columns)), dtype=float)
    for replicate in range(n_resamples):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        multiplicities = np.bincount(sampled, minlength=n_clusters)
        sampled_outcome_rows = np.einsum("c,co->o", multiplicities, row_counts)
        if np.any(sampled_outcome_rows == 0):
            raise ValueError(f"{outcome_column} must contain both outcome classes")
        sampled_sums = np.einsum("c,cof->of", multiplicities, sums)
        sampled_counts = np.einsum("c,cof->of", multiplicities, counts)
        with np.errstate(divide="ignore", invalid="ignore"):
            samples[replicate] = (
                sampled_sums[1] / sampled_counts[1]
                - sampled_sums[0] / sampled_counts[0]
            )

    alpha = (1.0 - confidence_level) / 2.0
    return pd.DataFrame(
        {
            "feature": value_columns,
            "term": "statistic",
            "estimate": estimate,
            "bootstrap_mean": samples.mean(axis=0),
            "bootstrap_standard_error": (
                samples.std(axis=0, ddof=1) if n_resamples > 1 else np.nan
            ),
            "ci_lower": np.quantile(samples, alpha, axis=0),
            "ci_upper": np.quantile(samples, 1.0 - alpha, axis=0),
            "n_resamples": n_resamples,
        }
    )


def mean_outcome_contrast(
    frame: pd.DataFrame,
    *,
    value_column: str,
    outcome_column: str = "resolved",
) -> float:
    """Return mean(value | outcome=1) minus mean(value | outcome=0)."""
    means = frame.groupby(outcome_column)[value_column].mean()
    if not {0, 1}.issubset(means.index):
        raise ValueError(f"{outcome_column} must contain both outcome classes")
    return float(means.loc[1] - means.loc[0])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prefix-features parquet file")
    parser.add_argument("--value", required=True)
    parser.add_argument("--resamples", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=131313)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    frame = pd.read_parquet(args.input)
    result = cluster_bootstrap(
        frame,
        lambda sample: mean_outcome_contrast(sample, value_column=args.value),
        n_resamples=args.resamples,
        random_state=args.seed,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
    else:
        print(json.dumps(result.to_dict(orient="records"), indent=2))


if __name__ == "__main__":
    main()
