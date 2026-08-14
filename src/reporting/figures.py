"""Small deterministic Matplotlib plots used in the experiment report."""

from __future__ import annotations

import os
from pathlib import Path

_LOCAL_CACHE = Path(__file__).resolve().parents[2] / ".agenttrace" / "matplotlib"
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_CACHE))

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import pandas as pd


_MODEL_LABELS = {
    "static_logistic": "Static prior",
    "telemetry_logistic": "Telemetry only",
    "combined_logistic": "Static + telemetry",
    "hist_gradient_boosting": "HistGradientBoosting",
    "prevalence": "Prevalence",
}


def _save_figure(fig, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = None
    if path.suffix.lower() == ".pdf":
        metadata = {"Creator": "AgentTrace", "CreationDate": None, "ModDate": None}
    elif path.suffix.lower() == ".svg":
        metadata = {"Creator": "AgentTrace", "Date": None}
    elif path.suffix.lower() == ".png":
        metadata = {"Software": "AgentTrace"}
    fig.savefig(path, dpi=160, bbox_inches="tight", metadata=metadata)
    fig.clear()
    return path


def _new_figure(figsize: tuple[float, float]):
    fig = Figure(figsize=figsize, layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots()


def plot_signal_emergence(
    results: pd.DataFrame,
    output_path: str | Path,
    *,
    metric: str = "failure_pr_auc",
    checkpoint_column: str = "checkpoint",
    model_column: str = "model",
) -> Path:
    """Save fixed-checkpoint model curves for one bounded probability metric."""
    required = {checkpoint_column, model_column, metric}
    missing = required.difference(results.columns)
    if missing:
        raise KeyError(f"Missing plot columns: {', '.join(sorted(missing))}")
    if results.empty:
        raise ValueError("results cannot be empty")

    labels = {
        "failure_pr_auc": "Failure PR-AUC",
        "brier": "Brier score",
        "roc_auc": "ROC-AUC",
        "log_loss": "Log loss",
    }
    with matplotlib.rc_context(
        {"font.size": 10, "axes.grid": True, "grid.alpha": 0.25}
    ):
        fig, ax = _new_figure((6.4, 4.0))
        for model_name in sorted(results[model_column].astype(str).unique()):
            model_rows = results[results[model_column].astype(str) == model_name].sort_values(
                checkpoint_column, kind="stable"
            )
            ax.plot(
                model_rows[checkpoint_column],
                model_rows[metric],
                marker="o",
                linewidth=1.8,
                label=_MODEL_LABELS.get(model_name, model_name),
            )
        ax.set_xlabel("Observable actions (K)")
        ax.set_ylabel(labels.get(metric, metric.replace("_", " ").title()))
        if metric in {"failure_pr_auc", "brier", "roc_auc"}:
            ax.set_ylim(0.0, 1.0)
        ax.legend(frameon=False)
        return _save_figure(fig, output_path)


def plot_calibration(
    reliability: pd.DataFrame,
    output_path: str | Path,
    *,
    model_column: str = "model",
) -> Path:
    """Save reliability curves from ``evaluation.calibration.reliability_data``."""
    required = {"mean_predicted", "fraction_positive"}
    missing = required.difference(reliability.columns)
    if missing:
        raise KeyError(f"Missing plot columns: {', '.join(sorted(missing))}")
    if reliability.empty:
        raise ValueError("reliability data cannot be empty")

    data = reliability.copy()
    if model_column not in data:
        data[model_column] = "model"
    with matplotlib.rc_context(
        {"font.size": 10, "axes.grid": True, "grid.alpha": 0.25}
    ):
        fig, ax = _new_figure((5.0, 5.0))
        ax.plot([0, 1], [0, 1], color="0.45", linestyle="--", label="Ideal")
        for model_name in sorted(data[model_column].astype(str).unique()):
            model_rows = data[data[model_column].astype(str) == model_name].sort_values(
                "mean_predicted", kind="stable"
            )
            ax.plot(
                model_rows["mean_predicted"],
                model_rows["fraction_positive"],
                marker="o",
                linewidth=1.8,
                label=_MODEL_LABELS.get(model_name, model_name),
            )
        ax.set(
            xlabel="Mean predicted success probability",
            ylabel="Observed success fraction",
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            aspect="equal",
        )
        ax.legend(frameon=False)
        return _save_figure(fig, output_path)
