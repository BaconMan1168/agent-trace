from pathlib import Path

import numpy as np
import pandas as pd

from src.protocol_completion.run_controls import (
    arbitrary_hash_feature,
    future_mutation_fixture_control,
    run_negative_controls,
)
from tests.test_protocol_completion_transfer import TELEMETRY, _working_frame


def test_arbitrary_hash_is_stable_and_bounded() -> None:
    values = pd.Series(["a", "b", "a"])

    first = arbitrary_hash_feature(values)
    second = arbitrary_hash_feature(values)

    assert first.equals(second)
    assert first.between(0, 1).all()
    assert first.iloc[0] == first.iloc[2]


def test_future_mutation_control_does_not_recompute_frozen_features() -> None:
    result = future_mutation_fixture_control(3)

    assert result["invariant_holds"]
    assert not result["frozen_feature_extraction_rerun"]
    assert result["mutated_future_rows"] > 0


def test_negative_controls_write_separate_diagnostic_models(tmp_path: Path) -> None:
    working = _working_frame()
    index = working[["trajectory_id"]].assign(
        n_events_total=np.arange(len(working)) + 5,
        reference_patch_files=1,
        reference_patch_lines=np.arange(len(working)) + 1,
    )
    stage_dir = tmp_path / "protocol_completion" / "04_controls"

    metrics, predictions, _ = run_negative_controls(
        working,
        index,
        stage_dir,
        telemetry=TELEMETRY,
        checkpoint=3,
        cv_folds=3,
        random_state=4,
        calibration_method="sigmoid",
        target_fprs=[0.25],
        tune=False,
    )

    assert set(metrics["control"]) == {
        "grouped_label_permutation",
        "arbitrary_hash",
        "diagnostic_leakage_oracle",
    }
    assert predictions["control"].nunique() == 3
    assert len(list((stage_dir / "fitted").glob("*.joblib"))) == 3
