from collections import Counter

from src.data.sample_stream import _audit_tables, _sampling_seed, sample_rows

import pandas as pd
import pytest


DOMAIN = {
    "name": "openhands_minimax_m25",
    "scaffold": "OpenHands",
    "model_family": "MiniMax-M2.5",
    "source_outcomes": {"resolved": 40, "unresolved": 60, "unknown": 10},
}


def _row(trajectory_id: str, outcome: int) -> dict:
    return {
        "trajectory_id": trajectory_id,
        "instance_id": f"task-{trajectory_id}",
        "repo": "owner/repo",
        "language": "python",
        "resolved": outcome,
        "metadata": {
            "category": "bug-fix",
            "reference_patch": {"num_modified_files": 1, "num_modified_lines": 3},
            "model_patch": {"patch": "must not persist"},
        },
        "trajectory": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "execute_bash",
                            "arguments": '{"command":"cat app.py"}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": "print('ok')"},
        ],
    }


def test_sampling_skips_unknowns_and_never_persists_model_patch() -> None:
    rows = [_row("unknown", -1), _row("failed", 0), _row("success", 1)]

    index, events, encountered = sample_rows(rows, DOMAIN, target=2)

    assert [row["trajectory_id"] for row in index] == ["failed", "success"]
    assert encountered == Counter({-1: 1, 0: 1, 1: 1})
    assert all("model_patch" not in row for row in index)
    assert all("content" not in event for event in events)
    assert [event["event_idx"] for event in events] == [1, 1]


def test_sample_audit_uses_task_outcomes_and_source_prevalence() -> None:
    index = pd.DataFrame(
        {
            "domain": [DOMAIN["name"]] * 4,
            "resolved": [0, 0, 1, 1],
        }
    )

    marginals, comparison = _audit_tables(
        index, {DOMAIN["name"]: Counter({0: 2, 1: 2, -1: 1})}, [DOMAIN]
    )

    assert marginals.loc[0, "encountered_unknown"] == 1
    assert comparison.loc[0, "source_success_prevalence"] == 0.4
    assert comparison.loc[0, "absolute_deviation_pp"] == pytest.approx(10.0)
    assert comparison.loc[0, "audit_status"] == "fail"


def test_development_and_final_sampling_use_distinct_explicit_seeds() -> None:
    config = {"sampling": {"seed": 7, "development_seed": 11}}

    assert _sampling_seed(config, dev_mode=True) == 11
    assert _sampling_seed(config, dev_mode=False) == 7

    config["sampling"]["development_seed"] = 7
    with pytest.raises(ValueError, match="must differ"):
        _sampling_seed(config, dev_mode=True)
