"""Long-form descriptive summaries for compact prefix-feature tables."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd


def summarize_descriptives(
    frame: pd.DataFrame,
    features: Sequence[str],
    *,
    group_columns: Sequence[str] = ("checkpoint", "resolved", "domain"),
) -> pd.DataFrame:
    """Summarize numeric telemetry by checkpoint, outcome, and domain."""
    features = tuple(features)
    group_columns = tuple(group_columns)
    missing = sorted(set((*features, *group_columns)) - set(frame.columns))
    if missing:
        raise KeyError(f"Missing columns: {', '.join(missing)}")
    if not features:
        raise ValueError("At least one feature is required")

    rows: list[dict[str, object]] = []
    grouped = frame.groupby(list(group_columns), sort=True, dropna=False, observed=True)
    for group_key, group in grouped:
        keys = group_key if isinstance(group_key, tuple) else (group_key,)
        identity = dict(zip(group_columns, keys))
        for feature in features:
            values = pd.to_numeric(group[feature], errors="coerce")
            observed = values.dropna()
            rows.append(
                {
                    **identity,
                    "feature": feature,
                    "n": int(len(group)),
                    "n_observed": int(observed.size),
                    "n_missing": int(values.isna().sum()),
                    "missing_rate": float(values.isna().mean()),
                    "mean": float(observed.mean()) if not observed.empty else float("nan"),
                    "sd": float(observed.std(ddof=1)) if observed.size > 1 else float("nan"),
                    "median": float(observed.median()) if not observed.empty else float("nan"),
                    "q1": float(observed.quantile(0.25)) if not observed.empty else float("nan"),
                    "q3": float(observed.quantile(0.75)) if not observed.empty else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Prefix-features parquet file")
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = summarize_descriptives(pd.read_parquet(args.input), args.features)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
    else:
        print(json.dumps(result.to_dict(orient="records"), indent=2))


if __name__ == "__main__":
    main()

