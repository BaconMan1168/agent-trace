"""Task-grouped label permutation utilities and a mean-contrast CLI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.bootstrap import mean_outcome_contrast


def permute_grouped_labels(
    frame: pd.DataFrame,
    *,
    label_column: str = "resolved",
    group_column: str = "instance_id",
    rng: np.random.Generator | None = None,
    random_state: int = 131313,
) -> pd.DataFrame:
    """Return a copy with one label permuted across whole task groups."""
    missing = sorted({label_column, group_column} - set(frame.columns))
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    if frame[group_column].isna().any() or frame[label_column].isna().any():
        raise ValueError("Group and label columns cannot contain missing values")
    labels_per_group = frame.groupby(group_column, sort=True, dropna=False)[label_column].nunique(
        dropna=False
    )
    if (labels_per_group != 1).any():
        raise ValueError("Grouped-label permutation requires one label per group")

    rng = np.random.default_rng(random_state) if rng is None else rng
    group_labels = frame.groupby(group_column, sort=True, dropna=False)[label_column].first()
    shuffled = group_labels.to_numpy(copy=True)
    rng.shuffle(shuffled)
    mapping = dict(zip(group_labels.index, shuffled))
    result = frame.copy()
    result[label_column] = result[group_column].map(mapping)
    return result


def grouped_permutation_test(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    label_column: str = "resolved",
    group_column: str = "instance_id",
    n_permutations: int = 1_000,
    alternative: str = "two-sided",
    random_state: int = 131313,
) -> pd.DataFrame:
    """Test a scalar statistic after permuting labels at task-group level."""
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be two-sided, greater, or less")

    observed = float(statistic(frame))
    rng = np.random.default_rng(random_state)
    null = np.array(
        [
            float(
                statistic(
                    permute_grouped_labels(
                        frame,
                        label_column=label_column,
                        group_column=group_column,
                        rng=rng,
                    )
                )
            )
            for _ in range(n_permutations)
        ]
    )
    if alternative == "two-sided":
        extreme = np.abs(null) >= abs(observed)
    elif alternative == "greater":
        extreme = null >= observed
    else:
        extreme = null <= observed
    p_value = (int(extreme.sum()) + 1) / (n_permutations + 1)
    return pd.DataFrame(
        {
            "observed": [observed],
            "null_mean": [float(null.mean())],
            "p_value": [p_value],
            "alternative": [alternative],
            "n_permutations": [n_permutations],
        }
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prefix-features parquet file")
    parser.add_argument("--value", required=True)
    parser.add_argument("--permutations", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=131313)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    frame = pd.read_parquet(args.input)
    result = grouped_permutation_test(
        frame,
        lambda sample: mean_outcome_contrast(sample, value_column=args.value),
        n_permutations=args.permutations,
        random_state=args.seed,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
    else:
        print(json.dumps(result.to_dict(orient="records"), indent=2))


if __name__ == "__main__":
    main()
