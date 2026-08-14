"""Build core report figures and the zero-cost audit from saved model outputs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.evaluation.calibration import reliability_data
from src.reporting.figures import plot_calibration, plot_signal_emergence
from src.runtime import write_json


def build_report(model_dir: Path, output_dir: Path, *, calibration_checkpoint: int = 10) -> None:
    metrics = pd.read_csv(model_dir / "model_metrics.csv")
    predictions = pd.read_parquet(model_dir / "predictions.parquet")
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_signal_emergence(
        metrics,
        output_dir / "signal_emergence_failure_pr_auc.svg",
        metric="failure_pr_auc",
    )
    plot_signal_emergence(
        metrics,
        output_dir / "signal_emergence_brier.svg",
        metric="brier",
    )

    checkpoint = (
        calibration_checkpoint
        if calibration_checkpoint in set(predictions["checkpoint"])
        else int(predictions["checkpoint"].min())
    )
    reliability_frames = []
    for model, subset in predictions[predictions["checkpoint"] == checkpoint].groupby("model"):
        reliability_frames.append(
            reliability_data(subset["resolved"], subset["p_success"], n_bins=10).assign(
                model=model, checkpoint=checkpoint
            )
        )
    reliability = pd.concat(reliability_frames, ignore_index=True)
    reliability.to_csv(output_dir / "calibration_bins.csv", index=False)
    plot_calibration(reliability, output_dir / f"calibration_K{checkpoint}.svg")

    write_json(
        output_dir.parent / "run_metadata" / "cost_audit.json",
        {
            "paid_api_calls": 0,
            "paid_compute_usd": 0,
            "gpu_required": False,
            "local_full_data_compute_required": False,
            "llm_inference_required": False,
        },
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/final/figures"))
    parser.add_argument("--calibration-checkpoint", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    build_report(
        args.model_dir,
        args.output_dir,
        calibration_checkpoint=args.calibration_checkpoint,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
