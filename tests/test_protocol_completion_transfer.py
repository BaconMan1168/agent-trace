from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt

from src.protocol_completion.model_extensions import attach_frozen_split
from src.protocol_completion.run_transfer import (
    run_transfer_experiments,
    transfer_definitions,
)


TELEMETRY = [
    "action_entropy",
    "repeated_bigram_rate",
    "context_actions_before_first_edit",
    "edit_before_any_read",
    "repeat_edit_same_file_rate",
    "test_count",
    "test_after_edit",
    "error_rate",
    "recovery_after_error_rate",
    "output_volume_slope",
]


def _working_frame() -> pd.DataFrame:
    rows = []
    domains = [
        ("d1", "MiniMax", "OpenHands"),
        ("d2", "Qwen", "OpenHands"),
        ("d3", "MiniMax", "SWE-agent"),
        ("d4", "Qwen", "SWE-agent"),
    ]
    for domain, model, scaffold in domains:
        for split, count in (("train", 12), ("validation", 8), ("test", 8)):
            for index in range(count):
                value = (index % 4) / 3
                row = {
                    "trajectory_id": f"{domain}-{split}-{index}",
                    "instance_id": f"{domain}-{split}-task-{index}",
                    "checkpoint": 3,
                    "domain": domain,
                    "model_family": model,
                    "scaffold": scaffold,
                    "language": "python" if index % 2 else "go",
                    "category": "bug" if index % 2 else "feature",
                    "resolved": index % 2,
                    "split": split,
                }
                row.update({feature: value for feature in TELEMETRY})
                rows.append(row)
    return pd.DataFrame(rows)


def test_transfer_definitions_cover_all_required_directions() -> None:
    definitions = transfer_definitions(_working_frame())

    assert len(definitions) == 8
    assert sum(item["transfer_kind"] == "held_out_model" for item in definitions) == 2
    assert sum(item["transfer_kind"] == "held_out_scaffold" for item in definitions) == 2
    assert sum(item["transfer_kind"] == "leave_one_domain_out" for item in definitions) == 4


def test_attach_frozen_split_preserves_one_assignment_per_task() -> None:
    frame = _working_frame().drop(columns="split")
    mapping = _working_frame()[["instance_id", "split"]]

    result = attach_frozen_split(frame, mapping)

    assert result.groupby("instance_id")["split"].nunique().eq(1).all()


def test_transfer_unit_is_resumable_without_refitting(tmp_path: Path) -> None:
    working = _working_frame()
    definition = {
        "experiment": "lodo-d4",
        "transfer_kind": "leave_one_domain_out",
        "column": "domain",
        "source_values": ("d1", "d2", "d3"),
        "target_value": "d4",
    }
    stage_dir = tmp_path / "protocol_completion" / "02_transfer"

    first = run_transfer_experiments(
        working,
        stage_dir,
        telemetry=TELEMETRY,
        definitions=[definition],
        model_names=["combined_logistic"],
        target_fprs=[0.25],
        tune=False,
    )
    second = run_transfer_experiments(
        working,
        stage_dir,
        telemetry=TELEMETRY,
        definitions=[definition],
        model_names=["combined_logistic"],
        target_fprs=[0.25],
        tune=False,
    )

    pdt.assert_frame_equal(first[0], second[0])
    pdt.assert_frame_equal(first[1], second[1])
    assert first[0].loc[0, "target"] == "d4"
    assert first[0].loc[0, "n_test"] == 8
    assert list(stage_dir.glob("runs/*/completion.json"))
