import pandas as pd
import pandas.testing as pdt

from src.protocol_completion.model_extensions import STATIC_CATEGORICAL, fit_extension_model
from src.protocol_completion.run_importance import (
    grouped_family_permutation_importance,
    permute_family_by_cluster_blocks,
)
from tests.test_protocol_completion_transfer import TELEMETRY, _working_frame


def test_family_permutation_moves_joint_columns_as_cluster_blocks() -> None:
    frame = _working_frame().query("split == 'test'").reset_index(drop=True)
    frame["paired"] = frame["test_count"] * 10

    permuted = permute_family_by_cluster_blocks(
        frame,
        ["test_count", "paired"],
        rng=__import__("numpy").random.default_rng(4),
    )

    assert (permuted["paired"] == permuted["test_count"] * 10).all()
    assert sorted(permuted["test_count"]) == sorted(frame["test_count"])


def test_grouped_importance_is_deterministic_and_audits_empty_family() -> None:
    frame = _working_frame()
    train = frame[frame["split"] == "train"]
    validation = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]
    static = [column for column in STATIC_CATEGORICAL if column in frame]
    fitted, _ = fit_extension_model(
        train,
        validation,
        model_name="hist_gradient_boosting",
        static_categorical=static,
        telemetry=TELEMETRY,
        cv_folds=3,
        random_state=4,
        calibration_method="sigmoid",
        tune=False,
    )
    kwargs = {
        "features": [*static, *TELEMETRY],
        "feature_families": {
            "verification": ["test_count", "test_after_edit"],
            "file_concentration": [],
        },
        "n_repeats": 4,
        "random_state": 7,
    }

    first_summary, first_raw = grouped_family_permutation_importance(fitted, test, **kwargs)
    second_summary, second_raw = grouped_family_permutation_importance(fitted, test, **kwargs)

    pdt.assert_frame_equal(first_summary, second_summary)
    pdt.assert_frame_equal(first_raw, second_raw)
    assert set(first_raw["metric"]) == {"roc_auc", "failure_pr_auc", "brier", "log_loss"}
    skipped = first_summary[first_summary["family"] == "file_concentration"].iloc[0]
    assert skipped["status"] == "skipped"
