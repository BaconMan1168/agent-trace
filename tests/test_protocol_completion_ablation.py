from pathlib import Path

from src.protocol_completion.run_ablation import run_ablation_experiments
from tests.test_protocol_completion_transfer import TELEMETRY, _working_frame


def test_ablation_runs_full_and_available_families_and_audits_empty_family(
    tmp_path: Path,
) -> None:
    metrics, predictions, calibration, _ = run_ablation_experiments(
        _working_frame(),
        tmp_path / "protocol_completion" / "03_ablation",
        telemetry=TELEMETRY,
        feature_families={
            "verification": ["test_count", "test_after_edit"],
            "file_concentration": [],
        },
        model_names=["combined_logistic"],
        target_fprs=[0.25],
        tune=False,
    )

    assert set(metrics["ablation_family"]) == {
        "__FULL__",
        "verification",
        "file_concentration",
    }
    skipped = metrics[metrics["ablation_family"] == "file_concentration"].iloc[0]
    assert skipped["status"] == "skipped"
    assert skipped["reason"] == "no_registered_features"
    verification = metrics[metrics["ablation_family"] == "verification"].iloc[0]
    assert "test_count" in verification["removed_features"]
    assert "performance_loss_failure_pr_auc" in metrics
    assert predictions["ablation_family"].nunique() == 2
    assert calibration["ablation_family"].nunique() == 2
