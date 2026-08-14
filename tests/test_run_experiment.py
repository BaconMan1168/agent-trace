from pathlib import Path

import numpy as np
import pandas as pd

from src.models.run_experiment import run_modeling


def _prefix_frame(seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_groups = 60
    rows = n_groups * 2
    test_count = rng.poisson(2, rows)
    error_rate = rng.beta(2, 5, rows)
    logits = 0.4 * test_count - 2.0 * error_rate + rng.normal(0, 0.4, rows)
    return pd.DataFrame(
        {
            "trajectory_id": [f"trace-{index}" for index in range(rows)],
            "instance_id": np.repeat([f"task-{index}" for index in range(n_groups)], 2),
            "checkpoint": 3,
            "model_family": rng.choice(["MiniMax-M2.5", "Qwen3.5-122B"], rows),
            "scaffold": rng.choice(["OpenHands", "SWE-agent"], rows),
            "language": rng.choice(["python", "go"], rows),
            "category": rng.choice(["bug-fix", "enhancement"], rows),
            "action_entropy": rng.uniform(0, 1, rows),
            "repeated_bigram_rate": rng.uniform(0, 1, rows),
            "context_actions_before_first_edit": rng.integers(0, 4, rows),
            "edit_before_any_read": rng.integers(0, 2, rows),
            "repeat_edit_same_file_rate": rng.uniform(0, 1, rows),
            "test_count": test_count,
            "test_after_edit": rng.integers(0, 2, rows),
            "error_rate": error_rate,
            "recovery_after_error_rate": rng.uniform(0, 1, rows),
            "output_volume_slope": rng.normal(0, 2, rows),
            "resolved": rng.binomial(1, 1 / (1 + np.exp(-logits))),
        }
    )


def test_model_runner_writes_frozen_test_outputs(tmp_path: Path) -> None:
    output = tmp_path / "models"

    metrics, predictions = run_modeling(_prefix_frame(), output, tune=False)

    assert set(metrics["model"]) == {
        "prevalence",
        "static_logistic",
        "telemetry_logistic",
        "combined_logistic",
        "hist_gradient_boosting",
    }
    assert predictions["model"].nunique() == 5
    assert (output / "test_evaluation_complete.json").exists()
    assert (output / "split_mapping.parquet").exists()
