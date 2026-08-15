"""Pre-specified interaction, nonlinear, confounding, and GEE sensitivities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.protocol_completion.regression import fit_sensitivity_glm


DEFAULT_CONTROLS = ("model_family", "scaffold", "language", "category")


def _analysis_frame(
    frame: pd.DataFrame,
    numeric: Sequence[str],
    categorical: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    columns = [*numeric, *categorical, "resolved", "instance_id"]
    analysis = frame[columns].copy()
    for column in (*numeric, "resolved"):
        analysis[column] = pd.to_numeric(analysis[column], errors="coerce")
    analysis = analysis.dropna(subset=[*numeric, "resolved", "instance_id"])
    if analysis["resolved"].nunique() != 2 or analysis["instance_id"].nunique() < 2:
        raise ValueError("confirmatory model requires two classes and two clusters")
    standardized = pd.DataFrame(index=analysis.index)
    for column in numeric:
        scale = float(analysis[column].std(ddof=0))
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(f"non-varying confirmatory term: {column}")
        standardized[column] = (analysis[column] - analysis[column].mean()) / scale
    categorical_frame = analysis[list(categorical)].astype("string").fillna("__MISSING__")
    dummies = pd.get_dummies(categorical_frame, drop_first=True, dtype=float)
    groups = pd.factorize(analysis["instance_id"], sort=True)[0]
    return analysis, pd.concat([standardized, dummies], axis=1), groups


def fit_interaction_model(
    frame: pd.DataFrame,
    feature: str,
    modifier: str,
    *,
    categorical_controls: Sequence[str] = DEFAULT_CONTROLS,
) -> pd.DataFrame:
    """Fit one declared standardized feature × categorical modifier interaction."""
    controls = tuple(column for column in categorical_controls if column in frame)
    if modifier not in controls:
        controls = (*controls, modifier)
    analysis, design, groups = _analysis_frame(frame, [feature], controls)
    modifier_levels = sorted(analysis[modifier].astype("string").fillna("__MISSING__").unique())
    if len(modifier_levels) < 2:
        raise ValueError(f"interaction modifier has fewer than two levels: {modifier}")
    baseline = modifier_levels[0]
    interaction_terms = []
    modifier_values = analysis[modifier].astype("string").fillna("__MISSING__")
    for level in modifier_levels[1:]:
        name = f"{feature}:C({modifier})[{level}]"
        design[name] = design[feature] * (modifier_values == level).astype(float)
        interaction_terms.append((name, level))
    design = sm.add_constant(design, has_constant="add")
    fitted = sm.GLM(
        analysis["resolved"].astype(float), design.astype(float), family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": groups})
    confidence = fitted.conf_int(alpha=0.05)
    rows = []
    for term, level in interaction_terms:
        coefficient = float(fitted.params[term])
        rows.append(
            {
                "feature": feature,
                "modifier": modifier,
                "modifier_baseline": baseline,
                "modifier_level": level,
                "term": term,
                "coefficient": coefficient,
                "interaction_odds_ratio": float(np.exp(coefficient)),
                "ci_lower": float(np.exp(confidence.loc[term, 0])),
                "ci_upper": float(np.exp(confidence.loc[term, 1])),
                "p_value": float(fitted.pvalues[term]),
                "n_observations": int(fitted.nobs),
                "n_clusters": int(analysis["instance_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def fit_quadratic_sensitivity(
    frame: pd.DataFrame,
    feature: str,
    *,
    categorical_controls: Sequence[str] = DEFAULT_CONTROLS,
) -> pd.DataFrame:
    """Fit the restrained pre-specified standardized linear + quadratic transform."""
    controls = tuple(column for column in categorical_controls if column in frame)
    analysis, design, groups = _analysis_frame(frame, [feature], controls)
    quadratic = f"{feature}_squared"
    design[quadratic] = design[feature] ** 2
    design = sm.add_constant(design, has_constant="add")
    fitted = sm.GLM(
        analysis["resolved"].astype(float), design.astype(float), family=sm.families.Binomial()
    ).fit(cov_type="cluster", cov_kwds={"groups": groups})
    confidence = fitted.conf_int(alpha=0.05)
    rows = []
    for term in (feature, quadratic):
        coefficient = float(fitted.params[term])
        rows.append(
            {
                "feature": feature,
                "term": term,
                "coefficient": coefficient,
                "odds_ratio": float(np.exp(coefficient)),
                "ci_lower": float(np.exp(confidence.loc[term, 0])),
                "ci_upper": float(np.exp(confidence.loc[term, 1])),
                "p_value": float(fitted.pvalues[term]),
                "n_observations": int(fitted.nobs),
                "n_clusters": int(analysis["instance_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def confounding_demonstration(
    frame: pd.DataFrame,
    feature: str,
    *,
    final_length_column: str = "n_events_total",
) -> pd.DataFrame:
    """Compare naive, adjusted, and explicitly post-hoc final-length estimates."""
    variants = [
        ("naive", (), ()),
        ("task_agent_adjusted", (), DEFAULT_CONTROLS),
    ]
    if final_length_column in frame:
        variants.append(("adjusted_plus_final_length_posthoc", (final_length_column,), DEFAULT_CONTROLS))
    rows = []
    for name, numeric, categorical in variants:
        result = fit_sensitivity_glm(
            frame,
            [feature],
            numeric_controls=numeric,
            categorical_controls=categorical,
        )
        result.insert(0, "deployable", name != "adjusted_plus_final_length_posthoc")
        result.insert(0, "model", name)
        rows.append(result)
    combined = pd.concat(rows, ignore_index=True)
    naive = float(combined.loc[combined["model"] == "naive", "standardized_coefficient"].iloc[0])
    combined["coefficient_change_from_naive"] = combined["standardized_coefficient"] - naive
    return combined


def fit_gee_sensitivity(
    frame: pd.DataFrame,
    telemetry_features: Sequence[str],
    *,
    categorical_controls: Sequence[str] = DEFAULT_CONTROLS,
) -> pd.DataFrame:
    """Fit the optional exchangeable-correlation GEE for confirmatory features."""
    controls = tuple(column for column in categorical_controls if column in frame)
    analysis, design, groups = _analysis_frame(frame, telemetry_features, controls)
    design = sm.add_constant(design, has_constant="add")
    fitted = sm.GEE(
        analysis["resolved"].astype(float),
        design.astype(float),
        groups=groups,
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()
    confidence = fitted.conf_int(alpha=0.05)
    rows = []
    for feature in telemetry_features:
        coefficient = float(fitted.params[feature])
        rows.append(
            {
                "term": feature,
                "coefficient": coefficient,
                "odds_ratio": float(np.exp(coefficient)),
                "ci_lower": float(np.exp(confidence.loc[feature, 0])),
                "ci_upper": float(np.exp(confidence.loc[feature, 1])),
                "p_value": float(fitted.pvalues[feature]),
                "n_observations": int(len(analysis)),
                "n_clusters": int(analysis["instance_id"].nunique()),
                "status": "complete",
                "reason": "",
            }
        )
    return pd.DataFrame(rows)
