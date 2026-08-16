import numpy as np
import pandas as pd

from src.reporting.release_supplement import (
    hypothesis_association_summary,
    paired_transfer_kind_differences,
    transfer_metric_intervals,
)


def test_hypothesis_summary_reports_supported_opposed_and_inconclusive_results():
    frame = pd.DataFrame(
        {
            "checkpoint": [10, 10, 10],
            "variant": ["base"] * 3,
            "term": [
                "repeated_bigram_rate",
                "context_actions_before_first_edit",
                "test_count",
            ],
            "standardized_coefficient": [-0.2, -0.3, 0.01],
            "adjusted_odds_ratio": np.exp([-0.2, -0.3, 0.01]),
            "ci_lower": [0.7, 0.6, 0.8],
            "ci_upper": [0.9, 0.8, 1.2],
            "p_value": [0.001, 0.002, 0.8],
            "n_observations": [100] * 3,
            "n_clusters": [50] * 3,
        }
    )

    result = hypothesis_association_summary(frame)
    statuses = result.set_index("term")["hypothesis_result"].to_dict()

    assert statuses["repeated_bigram_rate"] == "supports_expected_direction"
    assert statuses["context_actions_before_first_edit"] == "opposes_expected_direction"
    assert statuses["test_count"] == "inconclusive"
    assert result["holm_p_value"].between(0, 1).all()
    assert result["analysis_role"].eq("post_release_exploratory_summary").all()
    assert result["multiplicity_family"].str.contains("not the original").all()


def _transfer_predictions() -> pd.DataFrame:
    rows = []
    labels = [0, 1, 0, 1, 0, 1, 0, 1]
    kinds = ["held_out_model", "held_out_scaffold", "leave_one_domain_out"]
    for kind_index, kind in enumerate(kinds):
        for model, probabilities in {
            "combined_logistic": [0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.1, 0.9],
            "hist_gradient_boosting": [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.05, 0.95],
        }.items():
            shifted = np.clip(np.asarray(probabilities) + kind_index * 0.01, 0, 1)
            for index, (label, probability) in enumerate(zip(labels, shifted)):
                rows.append(
                    {
                        "experiment": f"{kind}-source-to-target",
                        "transfer_kind": kind,
                        "source": "source",
                        "target": "target",
                        "trajectory_id": f"trace-{index}",
                        "instance_id": f"task-{index // 2}",
                        "checkpoint": 10,
                        "model": model,
                        "resolved": label,
                        "p_success": probability,
                    }
                )
    return pd.DataFrame(rows)


def test_transfer_intervals_are_clustered_and_deterministic():
    predictions = _transfer_predictions()

    first = transfer_metric_intervals(predictions, n_resamples=20, random_state=4)
    second = transfer_metric_intervals(predictions, n_resamples=20, random_state=4)

    pd.testing.assert_frame_equal(first, second)
    assert set(first["metric"]) == {"roc_auc", "failure_pr_auc", "brier", "log_loss"}
    assert first["n_clusters"].eq(4).all()
    assert first["n_attempted_resamples"].eq(20).all()


def test_transfer_kind_differences_use_paired_cluster_draws():
    result = paired_transfer_kind_differences(
        _transfer_predictions(), n_resamples=20, random_state=4
    )

    assert set(result["candidate_transfer_kind"]) == {"held_out_scaffold"}
    assert set(result["reference_transfer_kind"]) == {
        "held_out_model",
        "leave_one_domain_out",
    }
    assert result["paired_cluster_draws"].all()
    assert result["n_attempted_resamples"].eq(20).all()
