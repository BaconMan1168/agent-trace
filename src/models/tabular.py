"""Leakage-safe grouped splits and CPU-only tabular model pipelines."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation.metrics import classification_metrics
from src.models.baselines import PrevalenceClassifier

DEFAULT_FORBIDDEN_PATTERNS = (
    r"^resolved$",
    r"model_patch",
    r"final_patch",
    r"remaining_steps",
    r"trajectory_length_total",
    r"final_trajectory",
    r"^future_",
    r"percent_of_final",
)


def find_forbidden_columns(
    columns: Iterable[object],
    patterns: Sequence[str] = DEFAULT_FORBIDDEN_PATTERNS,
) -> list[str]:
    """Return feature columns matching any case-insensitive leakage pattern."""
    compiled = [re.compile(pattern, flags=re.IGNORECASE) for pattern in patterns]
    names = [str(column) for column in columns]
    return sorted({name for name in names if any(regex.search(name) for regex in compiled)})


def assert_no_forbidden_columns(
    columns: Iterable[object],
    patterns: Sequence[str] = DEFAULT_FORBIDDEN_PATTERNS,
) -> None:
    """Raise when a model matrix contains a known post-outcome/future feature."""
    forbidden = find_forbidden_columns(columns, patterns)
    if forbidden:
        raise ValueError(f"Forbidden model columns: {', '.join(forbidden)}")


scan_forbidden_columns = assert_no_forbidden_columns


def _split_counts(n_groups: int, fractions: Sequence[float]) -> np.ndarray:
    if n_groups < len(fractions):
        raise ValueError("At least three distinct groups are required")
    fraction_array = np.asarray(fractions, dtype=float)
    if (fraction_array <= 0).any() or not np.isclose(fraction_array.sum(), 1.0):
        raise ValueError("Split fractions must be positive and sum to 1")

    exact = fraction_array * n_groups
    counts = np.floor(exact).astype(int)
    remainder_order = np.argsort(-(exact - counts), kind="stable")
    for index in remainder_order[: n_groups - counts.sum()]:
        counts[index] += 1

    # With at least three groups, preserve a usable partition even for tiny smoke data.
    for empty_index in np.flatnonzero(counts == 0):
        donor_index = int(np.argmax(counts))
        counts[donor_index] -= 1
        counts[empty_index] += 1
    return counts


def grouped_split(
    frame: pd.DataFrame,
    *,
    group_column: str = "instance_id",
    train_size: float = 0.70,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 131313,
    split_column: str = "split",
) -> pd.DataFrame:
    """Return a copy with a deterministic train/validation/test group assignment."""
    if group_column not in frame:
        raise KeyError(f"Missing group column: {group_column}")
    if frame[group_column].isna().any():
        raise ValueError(f"{group_column} cannot contain missing values")

    groups = frame[group_column].drop_duplicates().to_numpy(copy=True)
    counts = _split_counts(
        len(groups), (train_size, validation_size, test_size)
    )
    shuffled = groups[np.random.default_rng(random_state).permutation(len(groups))]
    train_end = counts[0]
    validation_end = counts[0] + counts[1]
    assignments = {
        group: split
        for split, split_groups in (
            ("train", shuffled[:train_end]),
            ("validation", shuffled[train_end:validation_end]),
            ("test", shuffled[validation_end:]),
        )
        for group in split_groups
    }

    result = frame.copy()
    result[split_column] = result[group_column].map(assignments)
    return result


def assert_no_group_leakage(
    frame: pd.DataFrame,
    *,
    group_column: str = "instance_id",
    split_column: str = "split",
) -> None:
    """Raise if any group appears in more than one split."""
    counts = frame.groupby(group_column, dropna=False)[split_column].nunique()
    leaking = counts[counts > 1].index.tolist()
    if leaking:
        preview = ", ".join(map(str, leaking[:5]))
        raise ValueError(f"Groups assigned to multiple splits: {preview}")


def split_balance_audit(
    frame: pd.DataFrame,
    *,
    group_column: str = "instance_id",
    split_column: str = "split",
    outcome_column: str = "resolved",
    categorical_columns: Sequence[str] = (),
    identity_column: str = "trajectory_id",
) -> pd.DataFrame:
    """Summarize observed split balance without implying stratified assignment."""
    required = {group_column, split_column, outcome_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"Missing split-audit columns: {', '.join(missing)}")
    assert_no_group_leakage(
        frame, group_column=group_column, split_column=split_column
    )

    working = frame.copy()
    if identity_column in working:
        working = working.drop_duplicates(identity_column)
    available = [column for column in categorical_columns if column in working]
    rows: list[dict[str, object]] = []

    def append_rows(variable: str, values: pd.Series) -> None:
        labeled = working.assign(_audit_level=values.astype("string").fillna("__MISSING__"))
        level_totals = labeled.groupby("_audit_level", dropna=False).agg(
            level_rows=(outcome_column, "size"),
            level_clusters=(group_column, "nunique"),
        )
        for (level, split), subset in labeled.groupby(
            ["_audit_level", split_column], sort=True, dropna=False
        ):
            totals = level_totals.loc[level]
            rows.append(
                {
                    "variable": variable,
                    "level": str(level),
                    "split": str(split),
                    "n_rows": int(len(subset)),
                    "n_clusters": int(subset[group_column].nunique()),
                    "row_fraction_within_level": float(
                        len(subset) / totals["level_rows"]
                    ),
                    "cluster_fraction_within_level": float(
                        subset[group_column].nunique() / totals["level_clusters"]
                    ),
                    "success_prevalence": float(subset[outcome_column].mean()),
                }
            )

    append_rows("__OVERALL__", pd.Series("__ALL__", index=working.index))
    for column in available:
        append_rows(column, working[column])
    return pd.DataFrame(rows)


def _preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    scale_numeric: bool,
    dense_output: bool,
) -> ColumnTransformer:
    transformers = []
    if numeric_features:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), list(numeric_features)))
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "one_hot",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=not dense_output
                            ),
                        ),
                    ]
                ),
                list(categorical_features),
            )
        )
    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required")
    return ColumnTransformer(transformers, remainder="drop")


def build_logistic_pipeline(
    *,
    numeric_features: Sequence[str] = (),
    categorical_features: Sequence[str] = (),
    c: float = 1.0,
    random_state: int = 131313,
) -> Pipeline:
    """Build a median-imputed, standardized, one-hot logistic pipeline."""
    features = [*numeric_features, *categorical_features]
    assert_no_forbidden_columns(features)
    return Pipeline(
        [
            (
                "preprocess",
                _preprocessor(
                    numeric_features,
                    categorical_features,
                    scale_numeric=True,
                    dense_output=False,
                ),
            ),
            (
                "classifier",
                LogisticRegression(C=c, max_iter=1_000, random_state=random_state),
            ),
        ]
    )


def build_hist_gradient_boosting_pipeline(
    *,
    numeric_features: Sequence[str] = (),
    categorical_features: Sequence[str] = (),
    random_state: int = 131313,
) -> Pipeline:
    """Build a dense one-hot HistGradientBoosting CPU benchmark."""
    features = [*numeric_features, *categorical_features]
    assert_no_forbidden_columns(features)
    return Pipeline(
        [
            (
                "preprocess",
                _preprocessor(
                    numeric_features,
                    categorical_features,
                    scale_numeric=False,
                    dense_output=True,
                ),
            ),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=100,
                    learning_rate=0.1,
                    max_leaf_nodes=15,
                    min_samples_leaf=10,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_model_suite(
    *,
    static_numeric: Sequence[str] = (),
    static_categorical: Sequence[str] = (),
    telemetry_numeric: Sequence[str] = (),
    random_state: int = 131313,
) -> dict[str, object]:
    """Build the five pre-specified baseline and tabular models."""
    static_numeric = tuple(static_numeric)
    static_categorical = tuple(static_categorical)
    telemetry_numeric = tuple(telemetry_numeric)
    combined_numeric = (*static_numeric, *telemetry_numeric)
    assert_no_forbidden_columns(
        [*combined_numeric, *static_categorical]
    )

    return {
        "prevalence": PrevalenceClassifier(),
        "static_logistic": build_logistic_pipeline(
            numeric_features=static_numeric,
            categorical_features=static_categorical,
            random_state=random_state,
        ),
        "telemetry_logistic": build_logistic_pipeline(
            numeric_features=telemetry_numeric,
            random_state=random_state,
        ),
        "combined_logistic": build_logistic_pipeline(
            numeric_features=combined_numeric,
            categorical_features=static_categorical,
            random_state=random_state,
        ),
        "hist_gradient_boosting": build_hist_gradient_boosting_pipeline(
            numeric_features=combined_numeric,
            categorical_features=static_categorical,
            random_state=random_state,
        ),
    }


def _synthetic_frame(random_state: int = 131313) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    n_groups = 120
    rows_per_group = 2
    n_rows = n_groups * rows_per_group
    group_effect = np.repeat(rng.normal(0.0, 0.5, n_groups), rows_per_group)
    test_count = rng.poisson(2.0, n_rows).astype(float)
    error_rate = rng.beta(2.0, 5.0, n_rows)
    model_family = rng.choice(["MiniMax", "Qwen"], n_rows)
    scaffold = rng.choice(["OpenHands", "SWE-agent"], n_rows)
    logits = (
        -0.2
        + 0.5 * test_count
        - 2.5 * error_rate
        + 0.35 * (model_family == "Qwen")
        + group_effect
    )
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    return pd.DataFrame(
        {
            "instance_id": np.repeat(
                [f"task-{index:03d}" for index in range(n_groups)], rows_per_group
            ),
            "model_family": model_family,
            "scaffold": scaffold,
            "initial_issue_length": rng.lognormal(6.0, 0.5, n_rows),
            "test_count": test_count,
            "error_rate": error_rate,
            "resolved": rng.binomial(1, probabilities),
        }
    )


def run_smoke_test() -> dict[str, dict[str, float]]:
    """Fit and score every planned model on deterministic synthetic data."""
    frame = grouped_split(_synthetic_frame())
    assert_no_group_leakage(frame)
    train = frame[frame["split"] == "train"]
    test = frame[frame["split"] == "test"]
    feature_columns = [
        "model_family",
        "scaffold",
        "initial_issue_length",
        "test_count",
        "error_rate",
    ]
    assert_no_forbidden_columns(feature_columns)

    models = build_model_suite(
        static_numeric=["initial_issue_length"],
        static_categorical=["model_family", "scaffold"],
        telemetry_numeric=["test_count", "error_rate"],
    )
    results = {}
    for name, model in models.items():
        model.fit(train[feature_columns], train["resolved"])
        p_success = model.predict_proba(test[feature_columns])[:, 1]
        results[name] = classification_metrics(test["resolved"], p_success)
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="fit all planned models on a tiny synthetic grouped dataset",
    )
    args = parser.parse_args(argv)
    if not args.smoke_test:
        parser.error("no action requested; pass --smoke-test")
    print(json.dumps(run_smoke_test(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
