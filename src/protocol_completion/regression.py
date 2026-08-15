"""Small cluster-robust GLMs for protocol-completion sensitivities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit_sensitivity_glm(
    frame: pd.DataFrame,
    telemetry_features: Sequence[str],
    *,
    numeric_controls: Sequence[str] = (),
    categorical_controls: Sequence[str] = ("model_family", "scaffold", "language", "category"),
    outcome_column: str = "resolved",
    cluster_column: str = "instance_id",
) -> pd.DataFrame:
    """Fit one standardized clustered GLM and return telemetry effects only."""
    telemetry_features = tuple(telemetry_features)
    numeric_controls = tuple(numeric_controls)
    categorical_controls = tuple(column for column in categorical_controls if column in frame)
    required = {
        *telemetry_features,
        *numeric_controls,
        *categorical_controls,
        outcome_column,
        cluster_column,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"missing GLM columns: {', '.join(missing)}")
    columns = list(required)
    analysis = frame[columns].copy()
    numeric = (*telemetry_features, *numeric_controls)
    for column in (*numeric, outcome_column):
        analysis[column] = pd.to_numeric(analysis[column], errors="coerce")
    analysis = analysis.dropna(subset=[*numeric, outcome_column, cluster_column])
    if analysis[outcome_column].nunique() != 2:
        raise ValueError("sensitivity GLM requires both outcome classes")
    if analysis[cluster_column].nunique() < 2:
        raise ValueError("sensitivity GLM requires at least two clusters")

    design_numeric = pd.DataFrame(index=analysis.index)
    non_estimable: set[str] = set()
    for column in numeric:
        scale = float(analysis[column].std(ddof=0))
        if not np.isfinite(scale) or scale == 0.0:
            non_estimable.add(column)
            continue
        design_numeric[column] = (analysis[column] - analysis[column].mean()) / scale
    if categorical_controls:
        categorical = analysis[list(categorical_controls)].astype("string").fillna("__MISSING__")
        dummies = pd.get_dummies(categorical, drop_first=True, dtype=float)
    else:
        dummies = pd.DataFrame(index=analysis.index)
    design = sm.add_constant(pd.concat([design_numeric, dummies], axis=1), has_constant="add")
    groups = pd.factorize(analysis[cluster_column], sort=True)[0]
    fitted = sm.GLM(
        analysis[outcome_column].astype(float),
        design.astype(float),
        family=sm.families.Binomial(),
    ).fit(cov_type="cluster", cov_kwds={"groups": groups})
    confidence = fitted.conf_int(alpha=0.05)
    rows = []
    for feature in telemetry_features:
        if feature in non_estimable:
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
                    "n_observations": int(fitted.nobs),
                    "n_clusters": int(analysis[cluster_column].nunique()),
                }
            )
            continue
        coefficient = float(fitted.params[feature])
        rows.append(
            {
                "term": feature,
                "standardized_coefficient": coefficient,
                "standard_error": float(fitted.bse[feature]),
                "adjusted_odds_ratio": float(np.exp(coefficient)),
                "ci_lower": float(np.exp(confidence.loc[feature, 0])),
                "ci_upper": float(np.exp(confidence.loc[feature, 1])),
                "p_value": float(fitted.pvalues[feature]),
                "estimable": True,
                "n_observations": int(fitted.nobs),
                "n_clusters": int(analysis[cluster_column].nunique()),
            }
        )
    return pd.DataFrame(rows)
