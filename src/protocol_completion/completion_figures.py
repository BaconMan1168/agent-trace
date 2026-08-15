"""Compact final figures built only from saved protocol-completion tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.reporting.figures import _new_figure, _save_figure, plot_calibration


def plot_incremental_value(results: pd.DataFrame, output_path: Path) -> Path:
    data = results[
        results["reference_model"].eq("static_logistic")
        & results["candidate_model"].eq("combined_logistic")
        & results["metric"].eq("failure_pr_auc")
    ].sort_values("checkpoint")
    with matplotlib.rc_context({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25}):
        fig, ax = _new_figure((6.4, 4.0))
        estimate = data["difference_candidate_minus_reference"].to_numpy()
        lower = data["ci_lower"].to_numpy()
        upper = data["ci_upper"].to_numpy()
        ax.errorbar(
            data["checkpoint"],
            estimate,
            yerr=np.vstack((estimate - lower, upper - estimate)),
            marker="o",
            capsize=4,
            linewidth=1.8,
        )
        ax.axhline(0, color="0.4", linestyle="--")
        ax.set(xlabel="Observable actions (K)", ylabel="Δ failure PR-AUC (M3 − M1)")
        return _save_figure(fig, output_path)


def plot_low_fpr(results: pd.DataFrame, output_path: Path, *, checkpoint: int) -> Path:
    data = results[
        results["checkpoint"].eq(checkpoint)
        & results["model"].isin(["combined_logistic", "hist_gradient_boosting"])
    ]
    with matplotlib.rc_context({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25}):
        fig, ax = _new_figure((6.4, 4.0))
        for model, subset in data.groupby("model", sort=True):
            points = []
            for target in (0.05, 0.10):
                points.append(
                    (
                        float(subset[f"fpr_{target:g}_realized_fpr"].iloc[0]),
                        float(subset[f"fpr_{target:g}_failure_recall"].iloc[0]),
                    )
                )
            points.sort()
            ax.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                marker="o",
                linewidth=1.8,
                label=model.replace("_", " ").title(),
            )
        ax.set(xlabel="Realized false-positive rate", ylabel="Failure recall", xlim=(0, 0.13), ylim=(0, 1))
        ax.legend(frameon=False)
        return _save_figure(fig, output_path)


def _horizontal_bars(
    data: pd.DataFrame,
    output_path: Path,
    *,
    label_column: str,
    value_column: str,
    xlabel: str,
) -> Path:
    ordered = data.sort_values(value_column, kind="stable")
    with matplotlib.rc_context({"font.size": 9, "axes.grid": True, "grid.alpha": 0.2}):
        fig, ax = _new_figure((7.2, max(3.5, 0.28 * len(ordered))))
        ax.barh(ordered[label_column], ordered[value_column], color="#35618f")
        ax.axvline(0, color="0.35", linewidth=0.8)
        ax.set_xlabel(xlabel)
        return _save_figure(fig, output_path)


def plot_ablation(results: pd.DataFrame, output_path: Path, *, checkpoint: int) -> Path:
    data = results[
        results["checkpoint"].eq(checkpoint)
        & results["status"].eq("complete")
        & ~results["ablation_family"].eq("__FULL__")
    ].copy()
    data["label"] = data["model"].str.replace("_", " ") + " — " + data["ablation_family"]
    return _horizontal_bars(
        data,
        output_path,
        label_column="label",
        value_column="performance_loss_failure_pr_auc",
        xlabel="Failure PR-AUC loss after removing family",
    )


def plot_importance(results: pd.DataFrame, output_path: Path, *, checkpoint: int) -> Path:
    data = results[
        results["checkpoint"].eq(checkpoint)
        & results["status"].eq("complete")
        & results["metric"].eq("failure_pr_auc")
    ].copy()
    return _horizontal_bars(
        data,
        output_path,
        label_column="family",
        value_column="importance_mean",
        xlabel="Failure PR-AUC deterioration after permutation",
    )


def plot_transfer_matrix(results: pd.DataFrame, output_path: Path, *, checkpoint: int) -> Path:
    data = results[results["checkpoint"].eq(checkpoint)]
    matrix = data.pivot(index="experiment", columns="model", values="failure_pr_auc")
    with matplotlib.rc_context({"font.size": 8}):
        fig, ax = _new_figure((7.0, max(4.0, 0.45 * len(matrix))))
        image = ax.imshow(matrix.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(np.arange(len(matrix.columns)), matrix.columns, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(matrix.index)), matrix.index)
        for row in range(len(matrix.index)):
            for column in range(len(matrix.columns)):
                ax.text(column, row, f"{matrix.iloc[row, column]:.3f}", ha="center", va="center", color="white")
        ax.set_title(f"Held-out transfer failure PR-AUC at K={checkpoint}")
        fig.colorbar(image, ax=ax, label="Failure PR-AUC")
        return _save_figure(fig, output_path)


def plot_sample_audit(results: pd.DataFrame, output_path: Path) -> Path:
    data = results.sort_values("domain")
    x = np.arange(len(data))
    width = 0.36
    with matplotlib.rc_context({"font.size": 9, "axes.grid": True, "grid.alpha": 0.2}):
        fig, ax = _new_figure((7.2, 4.2))
        ax.bar(x - width / 2, data["source_success_prevalence"], width, label="Source")
        ax.bar(x + width / 2, data["sample_success_prevalence"], width, label="Sample")
        ax.set_xticks(x, data["domain"], rotation=25, ha="right")
        ax.set(ylabel="Success prevalence", ylim=(0, 1))
        ax.legend(frameon=False)
        return _save_figure(fig, output_path)


def plot_completion_calibration(
    results: pd.DataFrame, output_path: Path, *, checkpoint: int
) -> Path:
    return plot_calibration(results[results["checkpoint"].eq(checkpoint)], output_path)
