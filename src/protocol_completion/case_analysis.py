"""Retrospective lead-time, deterministic error-case, and unknown-label exports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


def _threshold(
    thresholds: Mapping[str, Mapping[str, float]], checkpoint: int, model: str, target_fpr: float
) -> float:
    key = f"K{checkpoint}:{model}"
    if key not in thresholds:
        raise KeyError(f"missing frozen threshold set: {key}")
    candidates = thresholds[key]
    for text, value in candidates.items():
        if np.isclose(float(text), target_fpr):
            return float(value)
    raise KeyError(f"missing frozen {target_fpr:g} FPR threshold for {key}")


def event_tail_totals(events: pd.DataFrame, checkpoints: Sequence[int]) -> pd.DataFrame:
    """Aggregate post-checkpoint action/output fields for retrospective evaluation."""
    required = {"trajectory_id", "event_idx", "output_chars"}
    missing = sorted(required - set(events.columns))
    if missing:
        raise KeyError(f"missing event columns: {', '.join(missing)}")
    working = events.copy()
    working["output_chars"] = pd.to_numeric(working["output_chars"], errors="coerce").fillna(0)
    if "args_chars" not in working:
        working["args_chars"] = np.nan
    working["args_chars"] = pd.to_numeric(working["args_chars"], errors="coerce")
    frames = []
    for checkpoint in sorted({int(value) for value in checkpoints}):
        tail = working[working["event_idx"] > checkpoint]
        aggregate = tail.groupby("trajectory_id", sort=False).agg(
            remaining_actions=("event_idx", "size"),
            remaining_tool_output_chars=("output_chars", "sum"),
            remaining_tool_argument_chars=("args_chars", "sum"),
        )
        aggregate["checkpoint"] = checkpoint
        frames.append(aggregate.reset_index())
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def lead_time_and_error_cases(
    predictions: pd.DataFrame,
    trajectory_index: pd.DataFrame,
    events: pd.DataFrame,
    thresholds: Mapping[str, Mapping[str, float]],
    *,
    target_fprs: Sequence[float],
    maximum_per_cell: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create alert savings summaries and bounded deterministic confusion-cell cases."""
    if maximum_per_cell < 1:
        raise ValueError("maximum_per_cell must be positive")
    metadata_columns = [
        column
        for column in (
            "trajectory_id",
            "domain",
            "model_family",
            "scaffold",
            "language",
            "category",
            "parse_confidence",
            "n_events_total",
        )
        if column in trajectory_index
    ]
    metadata = trajectory_index[metadata_columns].drop_duplicates("trajectory_id")
    working = predictions.merge(
        metadata,
        on="trajectory_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_index"),
    )
    tails = event_tail_totals(events, working["checkpoint"].unique())
    working = working.merge(
        tails, on=["trajectory_id", "checkpoint"], how="left", validate="many_to_one"
    )
    for column in (
        "remaining_actions",
        "remaining_tool_output_chars",
        "remaining_tool_argument_chars",
    ):
        working[column] = working[column].fillna(0)

    evaluated = []
    for (checkpoint, model), subset in working.groupby(["checkpoint", "model"], sort=True):
        for target_fpr in target_fprs:
            threshold = _threshold(thresholds, int(checkpoint), str(model), float(target_fpr))
            part = subset.copy()
            part["target_fpr"] = float(target_fpr)
            part["failure_threshold"] = threshold
            part["alert"] = part["p_failure"] >= threshold
            part["confusion_cell"] = np.select(
                [
                    (part["resolved"] == 0) & part["alert"],
                    (part["resolved"] == 1) & part["alert"],
                    (part["resolved"] == 0) & ~part["alert"],
                ],
                ["TP", "FP", "FN"],
                default="TN",
            )
            evaluated.append(part)
    all_cases = pd.concat(evaluated, ignore_index=True)

    summaries = []
    alerted = all_cases[all_cases["alert"]]
    savings = (
        "remaining_actions",
        "remaining_tool_output_chars",
        "remaining_tool_argument_chars",
    )
    for keys, subset in alerted.groupby(
        ["checkpoint", "model", "target_fpr", "resolved"], sort=True
    ):
        row = {
            "checkpoint": int(keys[0]),
            "model": keys[1],
            "target_fpr": float(keys[2]),
            "resolved": int(keys[3]),
            "n_alerts": int(len(subset)),
        }
        for column in savings:
            values = subset[column].to_numpy(dtype=float)
            row[f"{column}_median"] = float(np.median(values))
            row[f"{column}_q1"] = float(np.quantile(values, 0.25))
            row[f"{column}_q3"] = float(np.quantile(values, 0.75))
        row["remaining_assistant_chars_status"] = "unavailable_not_persisted"
        summaries.append(row)

    ranked = all_cases.copy()
    ranked["_risk_order"] = np.where(ranked["alert"], -ranked["p_failure"], ranked["p_failure"])
    ranked = ranked.sort_values(
        ["checkpoint", "model", "target_fpr", "confusion_cell", "_risk_order", "trajectory_id"],
        kind="stable",
    )
    selected = (
        ranked.groupby(
            ["checkpoint", "model", "target_fpr", "confusion_cell"], sort=False
        )
        .head(maximum_per_cell)
        .drop(columns="_risk_order")
        .reset_index(drop=True)
    )
    selected["case_rank"] = selected.groupby(
        ["checkpoint", "model", "target_fpr", "confusion_cell"], sort=False
    ).cumcount() + 1

    event_columns = [
        column
        for column in (
            "trajectory_id",
            "event_idx",
            "action_family",
            "result_status",
            "output_chars",
            "args_chars",
            "file_path",
            "parser_rule_id",
            "parser_warning",
        )
        if column in events
    ]
    selection_columns = [
        "trajectory_id",
        "checkpoint",
        "model",
        "target_fpr",
        "confusion_cell",
        "case_rank",
    ]
    timelines = selected[selection_columns].merge(
        events[event_columns], on="trajectory_id", how="left", validate="many_to_many"
    )
    return pd.DataFrame(summaries), selected, timelines


def unknown_label_audit(
    sample_marginals: pd.DataFrame,
    trajectory_index: pd.DataFrame,
    source_domains: Sequence[Mapping[str, object]],
) -> pd.DataFrame:
    """Report available unknown-label evidence and explicit unavailable comparisons."""
    required = {"domain", "sample_labeled", "encountered_unknown"}
    missing = sorted(required - set(sample_marginals.columns))
    if missing:
        raise KeyError(f"missing sampling-audit columns: {', '.join(missing)}")
    source_by_domain = {str(item["name"]): item["source_outcomes"] for item in source_domains}
    rows = []
    for record in sample_marginals.to_dict(orient="records"):
        domain = str(record["domain"])
        labeled = int(record["sample_labeled"])
        unknown = int(record["encountered_unknown"])
        source = source_by_domain.get(domain, {})
        source_total = sum(int(value) for value in source.values()) if source else 0
        rows.append(
            {
                "audit_type": "unknown_encounter_rate",
                "domain": domain,
                "covariate": "resolved_label",
                "level": "unknown",
                "known_sample_n": labeled,
                "encountered_unknown_n": unknown,
                "encountered_unknown_rate": unknown / (labeled + unknown),
                "source_unknown_rate": (
                    int(source.get("unknown", 0)) / source_total if source_total else np.nan
                ),
                "status": "complete",
                "reason": "",
            }
        )
    for covariate in ("language", "category"):
        if covariate in trajectory_index:
            for level, count in trajectory_index[covariate].astype("string").fillna(
                "__MISSING__"
            ).value_counts(dropna=False).items():
                rows.append(
                    {
                        "audit_type": "known_covariate_distribution",
                        "domain": "all",
                        "covariate": covariate,
                        "level": str(level),
                        "known_sample_n": int(count),
                        "encountered_unknown_n": np.nan,
                        "encountered_unknown_rate": np.nan,
                        "source_unknown_rate": np.nan,
                        "status": "complete",
                        "reason": "known cohort only; unknown-row covariates were not persisted",
                    }
                )
        rows.append(
            {
                "audit_type": "known_vs_unknown_covariates",
                "domain": "all",
                "covariate": covariate,
                "level": "__UNAVAILABLE__",
                "known_sample_n": int(len(trajectory_index)),
                "encountered_unknown_n": np.nan,
                "encountered_unknown_rate": np.nan,
                "source_unknown_rate": np.nan,
                "status": "skipped",
                "reason": "frozen sampler retained counts but discarded unknown-row metadata",
            }
        )
    return pd.DataFrame(rows)
