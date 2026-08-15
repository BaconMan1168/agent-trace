"""Cluster-robust binomial GLM for prefix telemetry associations."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


DEFAULT_STATIC_CONTROLS = ("model_family", "scaffold", "language", "category")


def fit_clustered_glm(
    frame: pd.DataFrame,
    telemetry_features: Sequence[str],
    *,
    static_categorical: Sequence[str] = DEFAULT_STATIC_CONTROLS,
    outcome_column: str = "resolved",
    cluster_column: str = "instance_id",
    checkpoint_column: str | None = "checkpoint",
) -> pd.DataFrame:
    """Fit checkpoint-specific adjusted GLMs and return standardized effects."""
    telemetry_features = tuple(telemetry_features)
    static_categorical = tuple(static_categorical)
    required = set((*telemetry_features, *static_categorical, outcome_column, cluster_column))
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    if not telemetry_features:
        raise ValueError("At least one telemetry feature is required")

    if checkpoint_column is not None and checkpoint_column in frame:
        results = []
        for checkpoint, checkpoint_frame in frame.groupby(checkpoint_column, sort=True):
            result = fit_clustered_glm(
                checkpoint_frame,
                telemetry_features,
                static_categorical=static_categorical,
                outcome_column=outcome_column,
                cluster_column=cluster_column,
                checkpoint_column=None,
            )
            result.insert(0, checkpoint_column, checkpoint)
            results.append(result)
        if not results:
            raise ValueError("No checkpoint rows remain for the GLM")
        return pd.concat(results, ignore_index=True)

    columns = [*telemetry_features, *static_categorical, outcome_column, cluster_column]
    analysis = frame.loc[:, columns].copy()
    for feature in telemetry_features:
        analysis[feature] = pd.to_numeric(analysis[feature], errors="coerce")
    analysis[outcome_column] = pd.to_numeric(analysis[outcome_column], errors="coerce")
    analysis = analysis.dropna(subset=[*telemetry_features, outcome_column, cluster_column])
    if analysis.empty:
        raise ValueError("No complete rows remain for the GLM")
    if not set(analysis[outcome_column].unique()).issubset({0, 1}):
        raise ValueError(f"{outcome_column} must be binary (0/1)")
    if analysis[outcome_column].nunique() != 2:
        raise ValueError(f"{outcome_column} must contain both outcome classes")
    if analysis[cluster_column].nunique() < 2:
        raise ValueError("At least two clusters are required")

    standardized = pd.DataFrame(index=analysis.index)
    non_estimable_features: set[str] = set()
    for feature in telemetry_features:
        scale = float(analysis[feature].std(ddof=0))
        if not np.isfinite(scale) or scale == 0.0:
            non_estimable_features.add(feature)
            continue
        standardized[feature] = (analysis[feature] - analysis[feature].mean()) / scale

    categorical = analysis.loc[:, static_categorical].astype("string").fillna("__MISSING__")
    controls = pd.get_dummies(categorical, drop_first=True, dtype=float, dummy_na=False)
    design = sm.add_constant(pd.concat([standardized, controls], axis=1), has_constant="add")
    groups = pd.factorize(analysis[cluster_column], sort=True)[0]
    result = sm.GLM(
        analysis[outcome_column].astype(float), design.astype(float), family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": groups})

    confidence = result.conf_int(alpha=0.05)
    n_clusters = int(analysis[cluster_column].nunique())
    rows = []
    for feature in telemetry_features:
        if feature in non_estimable_features:
            rows.append(
                {
                    "term": feature,
                    "standardized_coefficient": np.nan,
                    "standard_error": np.nan,
                    "adjusted_odds_ratio": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "p_value": 1.0,
                    "estimable": False,
                    "n_observations": int(result.nobs),
                    "n_clusters": n_clusters,
                }
            )
            continue
        coefficient = float(result.params[feature])
        rows.append(
            {
                "term": feature,
                "standardized_coefficient": coefficient,
                "standard_error": float(result.bse[feature]),
                "adjusted_odds_ratio": float(np.exp(coefficient)),
                "ci_lower": float(np.exp(confidence.loc[feature, 0])),
                "ci_upper": float(np.exp(confidence.loc[feature, 1])),
                "p_value": float(result.pvalues[feature]),
                "estimable": True,
                "n_observations": int(result.nobs),
                "n_clusters": n_clusters,
            }
        )
    return pd.DataFrame(rows)


fit_cluster_robust_glm = fit_clustered_glm


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prefix-features parquet file")
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--static-controls", nargs="*", default=list(DEFAULT_STATIC_CONTROLS))
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = fit_clustered_glm(
        pd.read_parquet(args.input),
        args.features,
        static_categorical=args.static_controls,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
    else:
        print(json.dumps(result.to_dict(orient="records"), indent=2))


if __name__ == "__main__":
    main()
