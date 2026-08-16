import numpy as np
import pandas as pd
import pandas.testing as pdt

from src.protocol_completion.model_extensions import STATIC_CATEGORICAL, fit_extension_model
from src.protocol_completion.run_importance import (
    grouped_family_permutation_importance,
    permute_family_by_cluster_blocks,
)
from tests.test_protocol_completion_transfer import TELEMETRY, _working_frame


def _original_permute_family_by_cluster_blocks(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    rng: np.random.Generator,
    group_column: str = "instance_id",
) -> pd.DataFrame:
    if not columns:
        raise ValueError("at least one family column is required")
    result = frame.copy()
    grouped = [
        group.sort_values("trajectory_id", kind="stable").index.to_numpy()
        for _, group in frame.groupby(group_column, sort=True)
    ]
    by_size: dict[int, list[np.ndarray]] = {}
    for indices in grouped:
        by_size.setdefault(len(indices), []).append(indices)
    for blocks in by_size.values():
        donor_order = rng.permutation(len(blocks))
        for recipient, donor_index in zip(blocks, donor_order):
            donor = blocks[int(donor_index)]
            result.loc[recipient, columns] = frame.loc[donor, columns].to_numpy()
    return result


def test_family_permutation_matches_original_algorithm_across_fuzzed_frames() -> None:
    columns = ["float_feature", "int_feature", "bool_feature"]
    for seed in range(25):
        frame_rng = np.random.default_rng(seed)
        group_sizes = frame_rng.integers(1, 5, size=40)
        row_count = int(group_sizes.sum())
        frame = pd.DataFrame(
            {
                "instance_id": np.repeat(np.arange(len(group_sizes)), group_sizes),
                "trajectory_id": frame_rng.integers(0, 3, size=row_count),
                "float_feature": frame_rng.normal(size=row_count),
                "int_feature": frame_rng.integers(0, 20, size=row_count),
                "bool_feature": frame_rng.random(row_count) > 0.5,
                "untouched": frame_rng.choice(["a", "b", "c"], size=row_count),
            },
            index=frame_rng.permutation(np.arange(1000, 1000 + 3 * row_count, 3)),
        )
        permutation_seed = seed + 10_000

        expected = _original_permute_family_by_cluster_blocks(
            frame, columns, rng=np.random.default_rng(permutation_seed)
        )
        actual = permute_family_by_cluster_blocks(
            frame, columns, rng=np.random.default_rng(permutation_seed)
        )

        pdt.assert_frame_equal(actual, expected)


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
