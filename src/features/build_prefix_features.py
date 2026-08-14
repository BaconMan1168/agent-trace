"""Build deterministic, leakage-safe features from normalized event prefixes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_CHECKPOINTS = (3, 5, 10, 20, 30)
ERROR_STATUSES = frozenset({"FAILURE", "TIMEOUT", "NOT_FOUND", "PARSE_ERROR"})
EDIT_ACTIONS = frozenset({"EDIT_FILE", "CREATE_FILE", "DELETE_FILE"})


def _as_bool(series: pd.Series) -> pd.Series:
    """Interpret normalized parser flags without treating non-empty strings as true."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna(False).isin((True, 1, "1", "true", "True", "TRUE"))


def _action_mask(prefix: pd.DataFrame, flag: str, families: Iterable[str]) -> pd.Series:
    from_family = prefix["action_family"].isin(families)
    if flag not in prefix:
        return from_family
    return from_family | _as_bool(prefix[flag])


def _rate(numerator: int, denominator: int) -> tuple[float, int]:
    return (numerator / denominator if denominator else 0.0, int(denominator == 0))


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    centered_x = x - x.mean()
    denominator = float(centered_x @ centered_x)
    return float(centered_x @ (y - y.mean()) / denominator) if denominator else 0.0


def _prefix_features(prefix: pd.DataFrame, checkpoint: int) -> dict[str, object]:
    actions = prefix["action_family"].astype(str).tolist()
    n_actions = len(actions)
    counts = pd.Series(actions, dtype="object").value_counts(sort=False).to_numpy(dtype=float)
    probabilities = counts / n_actions
    action_entropy = float(-(probabilities * np.log(probabilities)).sum())

    bigrams = list(zip(actions, actions[1:]))
    repeated_bigram_rate, repeated_bigram_denominator_zero = _rate(
        len(bigrams) - len(set(bigrams)), len(bigrams)
    )

    read_mask = _action_mask(prefix, "is_read", {"READ_FILE"})
    edit_mask = _action_mask(prefix, "is_edit", EDIT_ACTIONS)
    test_mask = _action_mask(prefix, "is_test", {"RUN_TEST"})

    edit_positions = np.flatnonzero(edit_mask.to_numpy())
    first_edit_position = int(edit_positions[0]) if len(edit_positions) else None
    no_edit_by_k = int(first_edit_position is None)
    context_actions_before_first_edit = (
        n_actions if first_edit_position is None else first_edit_position
    )
    edit_before_any_read = int(
        first_edit_position is not None and not read_mask.iloc[:first_edit_position].any()
    )

    file_paths = prefix.get("file_path", pd.Series(pd.NA, index=prefix.index, dtype="object"))
    edit_files = [
        str(path)
        for path in file_paths.loc[edit_mask]
        if pd.notna(path) and str(path).strip()
    ]
    edit_file_transitions = max(len(edit_files) - 1, 0)
    repeat_edit_count = sum(
        current == previous for previous, current in zip(edit_files, edit_files[1:])
    )
    repeat_edit_same_file_rate, repeat_edit_same_file_denominator_zero = _rate(
        repeat_edit_count, edit_file_transitions
    )

    test_positions = np.flatnonzero(test_mask.to_numpy())
    test_after_edit = int(
        first_edit_position is not None
        and bool(len(test_positions))
        and bool((test_positions > first_edit_position).any())
    )

    status_errors = prefix["result_status"].astype(str).str.upper().isin(ERROR_STATUSES)
    error_mask = status_errors
    if "is_error" in prefix:
        error_mask = error_mask | _as_bool(prefix["is_error"])
    errors = error_mask.to_numpy(dtype=bool)
    error_count = int(errors.sum())
    error_rate, error_rate_denominator_zero = _rate(error_count, n_actions)
    recoverable_error_positions = np.flatnonzero(errors[:-1])
    recovery_count = int(sum(not errors[position + 1] for position in recoverable_error_positions))
    recovery_after_error_rate, recovery_after_error_denominator_zero = _rate(
        recovery_count, len(recoverable_error_positions)
    )

    output_chars = pd.to_numeric(prefix["output_chars"], errors="raise").fillna(0.0)
    output_volume_slope = _ols_slope(
        prefix["event_idx"].to_numpy(dtype=float), output_chars.to_numpy(dtype=float)
    )

    return {
        "trajectory_id": prefix["trajectory_id"].iloc[0],
        "checkpoint": checkpoint,
        "active_at_K": True,
        "n_actions": n_actions,
        "action_entropy": action_entropy,
        "repeated_bigram_rate": repeated_bigram_rate,
        "repeated_bigram_denominator_zero": repeated_bigram_denominator_zero,
        "context_actions_before_first_edit": context_actions_before_first_edit,
        "no_edit_by_k": no_edit_by_k,
        "edit_before_any_read": edit_before_any_read,
        "repeat_edit_same_file_rate": repeat_edit_same_file_rate,
        "repeat_edit_same_file_denominator_zero": repeat_edit_same_file_denominator_zero,
        "test_count": int(test_mask.sum()),
        "test_after_edit": test_after_edit,
        "error_rate": error_rate,
        "error_rate_denominator_zero": error_rate_denominator_zero,
        "recovery_after_error_rate": recovery_after_error_rate,
        "recovery_after_error_denominator_zero": recovery_after_error_denominator_zero,
        "output_volume_slope": output_volume_slope,
    }


def build_prefix_features(
    events: pd.DataFrame,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
) -> pd.DataFrame:
    """Return one feature row for each trajectory that is active at each checkpoint.

    Events are truncated to ``event_idx <= checkpoint`` before any aggregation. Event
    indices must be the canonical contiguous, one-based action positions.
    """
    required = {"trajectory_id", "event_idx", "action_family", "result_status", "output_chars"}
    missing = sorted(required - set(events.columns))
    if missing:
        raise ValueError(f"missing required event columns: {', '.join(missing)}")

    checkpoints = tuple(int(checkpoint) for checkpoint in checkpoints)
    if not checkpoints or any(checkpoint < 1 for checkpoint in checkpoints):
        raise ValueError("checkpoints must contain positive integers")
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("checkpoints must be unique")
    if events.empty:
        return pd.DataFrame()
    if events["trajectory_id"].isna().any():
        raise ValueError("trajectory_id cannot be missing")

    prepared = events.copy()
    numeric_event_idx = pd.to_numeric(prepared["event_idx"], errors="raise")
    if not np.equal(numeric_event_idx, np.floor(numeric_event_idx)).all():
        raise ValueError("event_idx must contain integers")
    prepared["event_idx"] = numeric_event_idx.astype(int)
    if prepared.duplicated(["trajectory_id", "event_idx"]).any():
        raise ValueError("duplicate (trajectory_id, event_idx) events")
    prepared = prepared.sort_values(["trajectory_id", "event_idx"], kind="stable")

    rows: list[dict[str, object]] = []
    for _, trajectory in prepared.groupby("trajectory_id", sort=False):
        expected = np.arange(1, len(trajectory) + 1)
        if not np.array_equal(trajectory["event_idx"].to_numpy(), expected):
            raise ValueError("event_idx must be contiguous and one-based within each trajectory")
        max_event_idx = int(trajectory["event_idx"].iloc[-1])
        for checkpoint in checkpoints:
            if max_event_idx < checkpoint:
                continue
            prefix = trajectory.loc[trajectory["event_idx"] <= checkpoint]
            rows.append(_prefix_features(prefix, checkpoint))

    return pd.DataFrame(rows).sort_values(
        ["trajectory_id", "checkpoint"], kind="stable", ignore_index=True
    ) if rows else pd.DataFrame()


def attach_trajectory_metadata(
    features: pd.DataFrame, trajectory_index: pd.DataFrame
) -> pd.DataFrame:
    """Attach static covariates and outcome after prefix aggregation."""
    if features.empty:
        return features.copy()
    if "trajectory_id" not in trajectory_index:
        raise ValueError("trajectory index is missing trajectory_id")
    if trajectory_index["trajectory_id"].duplicated().any():
        raise ValueError("trajectory index must have unique trajectory_id values")
    metadata_columns = [
        column
        for column in (
            "trajectory_id",
            "instance_id",
            "repo",
            "language",
            "category",
            "model_family",
            "scaffold",
            "domain",
            "resolved",
            "parse_confidence",
        )
        if column in trajectory_index
    ]
    result = features.merge(
        trajectory_index[metadata_columns],
        on="trajectory_id",
        how="left",
        validate="many_to_one",
    )
    if "instance_id" in result and result["instance_id"].isna().any():
        raise ValueError("prefix features contain trajectory IDs absent from the index")
    return result


def _dev_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trajectory_id": ["dev"] * 5,
            "event_idx": [1, 2, 3, 4, 5],
            "action_family": ["READ_FILE", "EDIT_FILE", "RUN_TEST", "EDIT_FILE", "RUN_TEST"],
            "result_status": ["SUCCESS", "SUCCESS", "FAILURE", "SUCCESS", "SUCCESS"],
            "output_chars": [10, 20, 30, 40, 50],
            "file_path": ["src/app.py", "src/app.py", pd.NA, "src/app.py", pd.NA],
        }
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Normalized events parquet file")
    parser.add_argument("--trajectory-index", type=Path, help="Static metadata/outcome parquet")
    parser.add_argument("--output", type=Path, help="Output parquet file (prints JSON if omitted)")
    parser.add_argument("--checkpoints", nargs="+", type=int, default=list(DEFAULT_CHECKPOINTS))
    parser.add_argument("--dev-mode", action="store_true", help="Use a tiny fixture when input is omitted")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.input is None and not args.dev_mode:
        raise SystemExit("an input parquet path is required unless --dev-mode is set")
    events = _dev_fixture() if args.input is None else pd.read_parquet(args.input)
    result = build_prefix_features(events, checkpoints=args.checkpoints)
    if args.trajectory_index:
        result = attach_trajectory_metadata(result, pd.read_parquet(args.trajectory_index))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
    else:
        print(json.dumps(result.to_dict(orient="records"), indent=2))


if __name__ == "__main__":
    main()
