"""Parser, oracle-control, and output-tail inferential sensitivities."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.protocol_completion.regression import fit_sensitivity_glm


def inferential_sensitivities(
    prefix_features: pd.DataFrame,
    trajectory_index: pd.DataFrame,
    events: pd.DataFrame,
    telemetry_features: Sequence[str],
    *,
    checkpoint: int,
    tail_quantiles: tuple[float, float] = (0.01, 0.99),
) -> pd.DataFrame:
    """Repeat confirmatory effects under the three declared data sensitivities."""
    frame = prefix_features[prefix_features["checkpoint"] == checkpoint].copy()
    attach_columns = [
        column
        for column in (
            "trajectory_id",
            "parse_confidence",
            "reference_patch_files",
            "reference_patch_lines",
        )
        if column in trajectory_index and column not in frame
    ]
    if attach_columns:
        frame = frame.merge(
            trajectory_index[["trajectory_id", *attach_columns]].drop_duplicates("trajectory_id"),
            on="trajectory_id",
            how="left",
            validate="many_to_one",
        )
    output_totals = (
        events.assign(
            output_chars=pd.to_numeric(events["output_chars"], errors="coerce").fillna(0)
        )
        .groupby("trajectory_id", sort=False)["output_chars"]
        .sum()
        .rename("total_tool_output_chars")
    )
    frame = frame.merge(output_totals, on="trajectory_id", how="left", validate="many_to_one")
    frame["total_tool_output_chars"] = frame["total_tool_output_chars"].fillna(0)

    variants: list[tuple[str, pd.DataFrame, tuple[str, ...]]] = [("base", frame, ())]
    if "parse_confidence" in frame:
        variants.append(("high_parser_confidence", frame[frame["parse_confidence"] == "high"], ()))
    oracle_controls = tuple(
        column
        for column in ("reference_patch_files", "reference_patch_lines")
        if column in frame
    )
    if oracle_controls:
        variants.append(("oracle_task_complexity", frame, oracle_controls))
    lower, upper = frame["total_tool_output_chars"].quantile(tail_quantiles).tolist()
    central = frame[frame["total_tool_output_chars"].between(lower, upper, inclusive="both")]
    variants.append(("exclude_output_tails", central, ()))

    rows = []
    for variant, subset, numeric_controls in variants:
        try:
            result = fit_sensitivity_glm(
                subset,
                telemetry_features,
                numeric_controls=numeric_controls,
            )
            result.insert(0, "reason", "")
            result.insert(0, "status", "complete")
        except (KeyError, ValueError, np.linalg.LinAlgError) as error:
            result = pd.DataFrame(
                [
                    {
                        "status": "skipped",
                        "reason": str(error),
                        "term": feature,
                        "estimable": False,
                        "n_observations": int(len(subset)),
                        "n_clusters": int(subset["instance_id"].nunique()),
                    }
                    for feature in telemetry_features
                ]
            )
        result.insert(0, "numeric_controls", ";".join(numeric_controls))
        result.insert(0, "variant", variant)
        result.insert(0, "checkpoint", int(checkpoint))
        rows.append(result)
    return pd.concat(rows, ignore_index=True)
