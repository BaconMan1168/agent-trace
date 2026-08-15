"""Frozen-prediction bootstrap, calibration, and subgroup summaries."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.evaluation.calibration import reliability_data
from src.evaluation.metrics import classification_metrics


METRICS = ("roc_auc", "failure_pr_auc", "brier", "log_loss")


def _validate_predictions(predictions: pd.DataFrame) -> None:
    required = {"trajectory_id", "instance_id", "checkpoint", "model", "resolved", "p_success"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise KeyError(f"missing prediction columns: {', '.join(missing)}")
    if predictions.duplicated(["trajectory_id", "checkpoint", "model"]).any():
        raise ValueError("predictions must be unique by trajectory, checkpoint, and model")


def paired_cluster_metric_bootstrap(
    predictions: pd.DataFrame,
    *,
    comparisons: Sequence[tuple[str, str]],
    n_resamples: int = 1_000,
    confidence_level: float = 0.95,
    random_state: int = 131313,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return metric CIs and paired differences from identical cluster draws."""
    _validate_predictions(predictions)
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1")

    metric_rows: list[dict[str, object]] = []
    difference_rows: list[dict[str, object]] = []
    alpha = (1.0 - confidence_level) / 2.0

    for checkpoint, checkpoint_frame in predictions.groupby("checkpoint", sort=True):
        identity = ["trajectory_id", "instance_id", "resolved"]
        metadata = checkpoint_frame[identity].drop_duplicates("trajectory_id")
        if metadata["trajectory_id"].duplicated().any():
            raise ValueError("trajectory metadata are not unique within checkpoint")
        probability_wide = checkpoint_frame.pivot(
            index="trajectory_id", columns="model", values="p_success"
        )
        aligned = metadata.set_index("trajectory_id").join(probability_wide, how="inner")
        model_names = sorted(checkpoint_frame["model"].astype(str).unique())
        if aligned[model_names].isna().any().any():
            raise ValueError(f"checkpoint {checkpoint} does not have paired model predictions")
        missing_models = sorted(
            {model for pair in comparisons for model in pair} - set(model_names)
        )
        if missing_models:
            raise ValueError(
                f"checkpoint {checkpoint} lacks comparison models: {', '.join(missing_models)}"
            )

        labels = aligned["resolved"].to_numpy(dtype=int)
        probabilities = {name: aligned[name].to_numpy(dtype=float) for name in model_names}
        point = {name: classification_metrics(labels, values) for name, values in probabilities.items()}
        cluster_codes, clusters = pd.factorize(aligned["instance_id"], sort=True)
        cluster_rows = [np.flatnonzero(cluster_codes == index) for index in range(len(clusters))]
        rng = np.random.default_rng(random_state + int(checkpoint))
        samples = {
            (model, metric): np.full(n_resamples, np.nan, dtype=float)
            for model in model_names
            for metric in METRICS
        }
        for replicate in range(n_resamples):
            drawn = rng.integers(0, len(clusters), size=len(clusters))
            row_indices = np.concatenate([cluster_rows[index] for index in drawn])
            sampled_labels = labels[row_indices]
            for model in model_names:
                values = classification_metrics(sampled_labels, probabilities[model][row_indices])
                for metric in METRICS:
                    samples[(model, metric)][replicate] = values[metric]

        for model in model_names:
            for metric in METRICS:
                values = samples[(model, metric)]
                finite = values[np.isfinite(values)]
                metric_rows.append(
                    {
                        "checkpoint": int(checkpoint),
                        "model": model,
                        "metric": metric,
                        "estimate": point[model][metric],
                        "bootstrap_mean": float(finite.mean()) if finite.size else np.nan,
                        "bootstrap_standard_error": (
                            float(finite.std(ddof=1)) if finite.size > 1 else np.nan
                        ),
                        "ci_lower": float(np.quantile(finite, alpha)) if finite.size else np.nan,
                        "ci_upper": (
                            float(np.quantile(finite, 1.0 - alpha)) if finite.size else np.nan
                        ),
                        "n_valid_resamples": int(finite.size),
                        "n_attempted_resamples": int(n_resamples),
                        "n_rows": int(len(aligned)),
                        "n_clusters": int(len(clusters)),
                    }
                )

        for reference, candidate in comparisons:
            for metric in METRICS:
                paired = samples[(candidate, metric)] - samples[(reference, metric)]
                finite = paired[np.isfinite(paired)]
                estimate = point[candidate][metric] - point[reference][metric]
                higher_is_better = metric in {"roc_auc", "failure_pr_auc"}
                difference_rows.append(
                    {
                        "checkpoint": int(checkpoint),
                        "reference_model": reference,
                        "candidate_model": candidate,
                        "metric": metric,
                        "difference_candidate_minus_reference": estimate,
                        "improvement": estimate if higher_is_better else -estimate,
                        "ci_lower": float(np.quantile(finite, alpha)) if finite.size else np.nan,
                        "ci_upper": (
                            float(np.quantile(finite, 1.0 - alpha)) if finite.size else np.nan
                        ),
                        "n_valid_resamples": int(finite.size),
                        "n_attempted_resamples": int(n_resamples),
                        "paired_cluster_draws": True,
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(difference_rows)


def _calibration_intercept_slope(
    labels: np.ndarray, probabilities: np.ndarray, clip: float
) -> tuple[float, float]:
    clipped = np.clip(probabilities, clip, 1.0 - clip)
    logits = np.log(clipped / (1.0 - clipped))
    if np.isclose(logits.std(), 0.0):
        return float("nan"), float("nan")
    design = sm.add_constant(logits, has_constant="add")
    try:
        fitted = sm.GLM(labels, design, family=sm.families.Binomial()).fit()
    except (ValueError, np.linalg.LinAlgError):
        return float("nan"), float("nan")
    return float(fitted.params[0]), float(fitted.params[1])


def calibration_summaries(
    predictions: pd.DataFrame,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
    probability_clip: float = 1.0e-6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize success-probability calibration for every checkpoint and model."""
    _validate_predictions(predictions)
    summary_rows = []
    bin_frames = []
    for (checkpoint, model), subset in predictions.groupby(["checkpoint", "model"], sort=True):
        labels = subset["resolved"].to_numpy(dtype=int)
        probabilities = subset["p_success"].to_numpy(dtype=float)
        intercept, slope = _calibration_intercept_slope(labels, probabilities, probability_clip)
        bins = reliability_data(labels, probabilities, n_bins=n_bins, strategy=strategy)
        bins.insert(0, "model", model)
        bins.insert(0, "checkpoint", int(checkpoint))
        bin_frames.append(bins)
        absolute_gaps = np.abs(bins["fraction_positive"] - bins["mean_predicted"])
        ece = float(np.average(absolute_gaps, weights=bins["count"]))
        summary_rows.append(
            {
                "checkpoint": int(checkpoint),
                "model": model,
                "n": int(len(subset)),
                "success_prevalence": float(labels.mean()),
                "mean_predicted_success": float(probabilities.mean()),
                "calibration_in_the_large": float(probabilities.mean() - labels.mean()),
                "calibration_intercept": intercept,
                "calibration_slope": slope,
                "ece": ece,
                **classification_metrics(labels, probabilities),
            }
        )
    return pd.DataFrame(summary_rows), pd.concat(bin_frames, ignore_index=True)


def subgroup_metrics(
    predictions: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    subgroup_columns: Sequence[str],
    minimum_rows: int,
    minimum_clusters: int,
) -> pd.DataFrame:
    """Evaluate declared subgroups while retaining an eligibility audit."""
    _validate_predictions(predictions)
    available = [column for column in subgroup_columns if column in metadata]
    attach = [column for column in available if column not in predictions]
    unique_metadata = metadata[["trajectory_id", *attach]].drop_duplicates("trajectory_id")
    working = predictions.merge(unique_metadata, on="trajectory_id", how="left", validate="many_to_one")
    rows = []
    for column in subgroup_columns:
        if column not in available:
            rows.append(
                {
                    "subgroup_type": column,
                    "subgroup": "__UNAVAILABLE__",
                    "eligible": False,
                    "ineligibility_reason": "column_unavailable",
                }
            )
            continue
        values = working[column].astype("string").fillna("__MISSING__")
        for (checkpoint, model, value), subset in working.assign(_value=values).groupby(
            ["checkpoint", "model", "_value"], sort=True, dropna=False
        ):
            n_rows = len(subset)
            n_clusters = subset["instance_id"].nunique()
            both_classes = subset["resolved"].nunique() == 2
            eligible = n_rows >= minimum_rows and n_clusters >= minimum_clusters and both_classes
            reasons = []
            if n_rows < minimum_rows:
                reasons.append("insufficient_rows")
            if n_clusters < minimum_clusters:
                reasons.append("insufficient_clusters")
            if not both_classes:
                reasons.append("single_class")
            metrics = (
                classification_metrics(subset["resolved"], subset["p_success"])
                if eligible
                else {metric: np.nan for metric in METRICS}
            )
            rows.append(
                {
                    "checkpoint": int(checkpoint),
                    "model": model,
                    "subgroup_type": column,
                    "subgroup": str(value),
                    "n_rows": int(n_rows),
                    "n_clusters": int(n_clusters),
                    "success_prevalence": float(subset["resolved"].mean()),
                    "eligible": bool(eligible),
                    "ineligibility_reason": ";".join(reasons),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def parser_sensitivity_metrics(
    predictions: pd.DataFrame, trajectory_index: pd.DataFrame
) -> pd.DataFrame:
    """Compare the full parsed cohort with the high-confidence parser subset."""
    if "parse_confidence" not in trajectory_index:
        return pd.DataFrame(
            [{"subset": "high_confidence", "eligible": False, "reason": "column_unavailable"}]
        )
    confidence = trajectory_index[["trajectory_id", "parse_confidence"]].drop_duplicates(
        "trajectory_id"
    )
    working = predictions.merge(confidence, on="trajectory_id", how="left", validate="many_to_one")
    frames = [("all", working), ("high_confidence", working[working["parse_confidence"] == "high"])]
    rows = []
    for subset_name, subset in frames:
        for (checkpoint, model), group in subset.groupby(["checkpoint", "model"], sort=True):
            eligible = group["resolved"].nunique() == 2
            metrics = (
                classification_metrics(group["resolved"], group["p_success"])
                if eligible
                else {metric: np.nan for metric in METRICS}
            )
            rows.append(
                {
                    "subset": subset_name,
                    "checkpoint": int(checkpoint),
                    "model": model,
                    "n_rows": int(len(group)),
                    "n_clusters": int(group["instance_id"].nunique()),
                    "eligible": bool(eligible),
                    "reason": "" if eligible else "single_class_or_empty",
                    **metrics,
                }
            )
    return pd.DataFrame(rows)
