import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from src.protocol_completion.case_analysis import (
    event_tail_totals,
    lead_time_and_error_cases,
    unknown_label_audit,
)
from src.protocol_completion.common import prepare_stage
from src.protocol_completion.evaluation_metrics import (
    calibration_summaries,
    paired_cluster_metric_bootstrap,
    parser_sensitivity_metrics,
    subgroup_metrics,
)
from src.protocol_completion.regression import fit_sensitivity_glm


def _predictions() -> pd.DataFrame:
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    rows = []
    for model, probabilities in {
        "static_logistic": [0.3, 0.7, 0.4, 0.6, 0.2, 0.8, 0.45, 0.55],
        "combined_logistic": [0.1, 0.9, 0.2, 0.8, 0.1, 0.9, 0.3, 0.7],
        "hist_gradient_boosting": [0.05, 0.95, 0.15, 0.85, 0.08, 0.92, 0.25, 0.75],
    }.items():
        for index, (label, probability) in enumerate(zip(labels, probabilities)):
            rows.append(
                {
                    "trajectory_id": f"trace-{index}",
                    "instance_id": f"task-{index // 2}",
                    "checkpoint": 3,
                    "model": model,
                    "domain": "a" if index < 4 else "b",
                    "resolved": label,
                    "p_success": probability,
                    "p_failure": 1 - probability,
                }
            )
    return pd.DataFrame(rows)


def test_paired_cluster_bootstrap_is_deterministic_and_reports_differences() -> None:
    kwargs = {
        "comparisons": [("static_logistic", "combined_logistic")],
        "n_resamples": 40,
        "random_state": 9,
    }
    first_metrics, first_differences = paired_cluster_metric_bootstrap(_predictions(), **kwargs)
    second_metrics, second_differences = paired_cluster_metric_bootstrap(_predictions(), **kwargs)

    pdt.assert_frame_equal(first_metrics, second_metrics)
    pdt.assert_frame_equal(first_differences, second_differences)
    assert set(first_metrics["metric"]) == {"roc_auc", "failure_pr_auc", "brier", "log_loss"}
    brier = first_differences[first_differences["metric"] == "brier"].iloc[0]
    assert brier["difference_candidate_minus_reference"] < 0
    assert brier["improvement"] > 0
    assert bool(brier["paired_cluster_draws"])


def test_calibration_and_subgroups_cover_every_model() -> None:
    predictions = _predictions()
    summary, bins = calibration_summaries(predictions, n_bins=4)
    metadata = pd.DataFrame(
        {
            "trajectory_id": [f"trace-{index}" for index in range(8)],
            "domain": ["a"] * 4 + ["b"] * 4,
            "language": ["python", "python", "go", "go"] * 2,
        }
    )
    subgroups = subgroup_metrics(
        predictions,
        metadata,
        subgroup_columns=["domain", "language", "scaffold"],
        minimum_rows=2,
        minimum_clusters=1,
    )

    assert summary["model"].nunique() == 3
    assert bins.groupby("model")["count"].sum().eq(8).all()
    assert summary["ece"].between(0, 1).all()
    assert "__UNAVAILABLE__" in set(subgroups["subgroup"])


def test_parser_sensitivity_uses_only_high_confidence_rows() -> None:
    index = pd.DataFrame(
        {
            "trajectory_id": [f"trace-{index}" for index in range(8)],
            "parse_confidence": ["high"] * 6 + ["medium"] * 2,
        }
    )
    result = parser_sensitivity_metrics(_predictions(), index)

    counts = result.groupby("subset")["n_rows"].sum()
    assert counts["all"] == 24
    assert counts["high_confidence"] == 18


def test_event_tail_and_cases_are_deterministic() -> None:
    predictions = _predictions()
    events = pd.DataFrame(
        {
            "trajectory_id": np.repeat([f"trace-{index}" for index in range(8)], 5),
            "event_idx": [1, 2, 3, 4, 5] * 8,
            "action_family": ["READ_FILE", "EDIT_FILE", "RUN_TEST", "EDIT_FILE", "RUN_TEST"] * 8,
            "result_status": ["SUCCESS"] * 40,
            "output_chars": np.arange(40),
            "args_chars": np.ones(40),
        }
    )
    index = pd.DataFrame(
        {
            "trajectory_id": [f"trace-{value}" for value in range(8)],
            "n_events_total": [5] * 8,
            "domain": ["a"] * 8,
        }
    )
    thresholds = {
        f"K3:{model}": {"0.05": 0.5, "0.1": 0.4}
        for model in predictions["model"].unique()
    }

    tails = event_tail_totals(events, [3])
    lead, cases, timelines = lead_time_and_error_cases(
        predictions,
        index,
        events,
        thresholds,
        target_fprs=[0.05],
        maximum_per_cell=2,
    )

    assert tails["remaining_actions"].eq(2).all()
    assert set(cases["confusion_cell"]) == {"TP", "TN"}
    assert cases.groupby(["model", "confusion_cell"]).size().le(2).all()
    assert timelines["event_idx"].notna().all()
    assert lead["remaining_assistant_chars_status"].eq("unavailable_not_persisted").all()


def test_unknown_audit_names_frozen_data_limitation() -> None:
    marginals = pd.DataFrame(
        {"domain": ["a"], "sample_labeled": [10], "encountered_unknown": [2]}
    )
    index = pd.DataFrame({"language": ["python"] * 10, "category": ["bug"] * 10})
    domains = [
        {
            "name": "a",
            "source_outcomes": {"resolved": 4, "unresolved": 4, "unknown": 2},
        }
    ]

    result = unknown_label_audit(marginals, index, domains)

    encounter = result[result["audit_type"] == "unknown_encounter_rate"].iloc[0]
    assert encounter["encountered_unknown_rate"] == pytest.approx(1 / 6)
    assert (result["status"] == "skipped").any()
    assert result["reason"].str.contains("not persisted").any()


def test_sensitivity_glm_accepts_numeric_oracle_controls() -> None:
    rng = np.random.default_rng(5)
    size = 120
    feature = rng.normal(size=size)
    oracle = rng.normal(size=size)
    probabilities = 1 / (1 + np.exp(-(0.8 * feature + 0.2 * oracle)))
    frame = pd.DataFrame(
        {
            "instance_id": np.repeat([f"task-{index}" for index in range(60)], 2),
            "resolved": rng.binomial(1, probabilities),
            "test_count": feature,
            "reference_patch_lines": oracle,
            "model_family": rng.choice(["a", "b"], size),
            "scaffold": rng.choice(["x", "y"], size),
            "language": rng.choice(["python", "go"], size),
            "category": rng.choice(["bug", "feature"], size),
        }
    )

    result = fit_sensitivity_glm(
        frame, ["test_count"], numeric_controls=["reference_patch_lines"]
    )

    assert result["term"].tolist() == ["test_count"]
    assert result["estimable"].all()


def test_completed_stage_marker_is_immutable(tmp_path) -> None:
    output_root = tmp_path / "protocol_completion"
    _, marker = prepare_stage(output_root, "evaluation")
    marker.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="immutable"):
        prepare_stage(output_root, "evaluation")
