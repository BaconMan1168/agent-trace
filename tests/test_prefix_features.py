import math

import pandas as pd
import pandas.testing as pdt
import pytest

from src.features.build_prefix_features import attach_trajectory_metadata, build_prefix_features


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trajectory_id": ["trace-1"] * 6,
            "event_idx": [1, 2, 3, 4, 5, 6],
            "action_family": [
                "READ_FILE",
                "EDIT_FILE",
                "RUN_TEST",
                "EDIT_FILE",
                "RUN_TEST",
                "SEARCH",
            ],
            "result_status": ["SUCCESS", "SUCCESS", "FAILURE", "SUCCESS", "SUCCESS", "SUCCESS"],
            "output_chars": [1, 3, 5, 7, 9, 1000],
            "file_path": ["a.py", "a.py", pd.NA, "a.py", pd.NA, pd.NA],
            "command": [pd.NA, pd.NA, "pytest", pd.NA, "pytest", pd.NA],
        }
    )


def test_feature_arithmetic_is_deterministic() -> None:
    row = build_prefix_features(_events(), checkpoints=[5]).iloc[0]

    expected_entropy = -(2 / 5 * math.log(2 / 5) * 2 + 1 / 5 * math.log(1 / 5))
    assert row["n_actions"] == 5
    assert row["action_entropy"] == pytest.approx(expected_entropy)
    assert row["repeated_bigram_rate"] == pytest.approx(1 / 4)
    assert row["context_actions_before_first_edit"] == 1
    assert row["no_edit_by_k"] == 0
    assert row["edit_before_any_read"] == 0
    assert row["repeat_edit_same_file_rate"] == 1.0
    assert row["test_count"] == 2
    assert row["test_after_edit"] == 1
    assert row["error_rate"] == pytest.approx(1 / 5)
    assert row["recovery_after_error_rate"] == 1.0
    assert row["output_volume_slope"] == pytest.approx(2.0)


def test_no_edit_uses_paired_indicator() -> None:
    events = _events().iloc[:3].copy()
    events["action_family"] = ["READ_FILE", "SEARCH", "RUN_TEST"]

    row = build_prefix_features(events, checkpoints=[3]).iloc[0]

    assert row["context_actions_before_first_edit"] == 3
    assert row["no_edit_by_k"] == 1
    assert row["edit_before_any_read"] == 0
    assert row["repeat_edit_same_file_rate"] == 0.0
    assert row["repeat_edit_same_file_denominator_zero"] == 1


def test_checkpoint_risk_set_contains_only_active_trajectories() -> None:
    short = _events().iloc[:3].assign(trajectory_id="short")
    long = _events().assign(trajectory_id="long")

    result = build_prefix_features(pd.concat([short, long], ignore_index=True), checkpoints=[3, 5])

    assert set(map(tuple, result[["trajectory_id", "checkpoint"]].to_numpy())) == {
        ("short", 3),
        ("long", 3),
        ("long", 5),
    }
    assert result["active_at_K"].all()


def test_future_mutation_cannot_change_prefix_features() -> None:
    original = _events()
    mutated = original.copy()
    future = mutated["event_idx"] > 3
    mutated.loc[future, "action_family"] = "DELETE_FILE"
    mutated.loc[future, "result_status"] = "TIMEOUT"
    mutated.loc[future, "output_chars"] = 9_999_999
    mutated.loc[future, "file_path"] = "future-secret.py"
    mutated.loc[future, "command"] = "future-secret-command"

    expected = build_prefix_features(original, checkpoints=[3])
    actual = build_prefix_features(mutated, checkpoints=[3])

    pdt.assert_frame_equal(actual, expected)


def test_flags_can_supply_action_and_error_classification() -> None:
    events = _events().iloc[:3].copy()
    events["action_family"] = "OTHER"
    events["result_status"] = "UNKNOWN"
    events["is_read"] = [True, False, False]
    events["is_edit"] = [False, True, False]
    events["is_test"] = [False, False, True]
    events["is_error"] = [False, False, True]

    row = build_prefix_features(events, checkpoints=[3]).iloc[0]

    assert row["context_actions_before_first_edit"] == 1
    assert row["test_count"] == 1
    assert row["test_after_edit"] == 1
    assert row["error_rate"] == pytest.approx(1 / 3)
    assert row["recovery_after_error_rate"] == 0.0
    assert row["recovery_after_error_denominator_zero"] == 1


def test_rejects_noncanonical_event_indices() -> None:
    events = _events().iloc[:3].copy()
    events["event_idx"] = [1, 2, 4]

    with pytest.raises(ValueError, match="contiguous and one-based"):
        build_prefix_features(events, checkpoints=[3])


def test_metadata_is_attached_after_prefix_aggregation() -> None:
    features = build_prefix_features(_events(), checkpoints=[3])
    index = pd.DataFrame(
        {
            "trajectory_id": ["trace-1"],
            "instance_id": ["task-1"],
            "domain": ["openhands_minimax_m25"],
            "resolved": [1],
        }
    )

    result = attach_trajectory_metadata(features, index)

    assert result.loc[0, "instance_id"] == "task-1"
    assert result.loc[0, "resolved"] == 1
