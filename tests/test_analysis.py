import numpy as np
import pandas as pd
import pandas.testing as pdt

from src.analysis.bootstrap import (
    cluster_bootstrap,
    cluster_bootstrap_mean_outcome_contrasts,
    mean_outcome_contrast,
)
from src.analysis.descriptives import summarize_descriptives
from src.analysis.inference import fit_clustered_glm
from src.analysis.permutation import grouped_permutation_test, permute_grouped_labels


def test_descriptives_are_grouped_and_long_form() -> None:
    frame = pd.DataFrame(
        {
            "checkpoint": [3, 3, 3, 3],
            "resolved": [0, 0, 1, 1],
            "domain": ["a", "a", "a", "a"],
            "error_rate": [0.5, np.nan, 0.0, 0.2],
            "test_count": [0, 2, 2, 4],
        }
    )

    result = summarize_descriptives(frame, ["error_rate", "test_count"])

    assert result["feature"].tolist() == ["error_rate", "test_count"] * 2
    failed_error = result[(result["resolved"] == 0) & (result["feature"] == "error_rate")].iloc[0]
    assert failed_error["n"] == 2
    assert failed_error["n_observed"] == 1
    assert failed_error["missing_rate"] == 0.5
    assert failed_error["median"] == 0.5


def _glm_frame(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_clusters = 80
    rows_per_cluster = 2
    size = n_clusters * rows_per_cluster
    test_count = rng.normal(size=size)
    error_rate = rng.normal(size=size)
    logits = 0.8 * test_count - 0.6 * error_rate + 0.3 * np.repeat(rng.normal(size=n_clusters), 2)
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    return pd.DataFrame(
        {
            "instance_id": np.repeat([f"task-{index}" for index in range(n_clusters)], 2),
            "resolved": rng.binomial(1, probabilities),
            "test_count": test_count,
            "error_rate": error_rate,
            "model_family": rng.choice(["MiniMax", "Qwen"], size),
            "scaffold": rng.choice(["OpenHands", "SWE-agent"], size),
            "language": rng.choice(["Python", "Java"], size),
            "category": rng.choice(["bug", "feature"], size),
        }
    )


def test_clustered_glm_returns_selected_standardized_effects() -> None:
    result = fit_clustered_glm(_glm_frame(), ["test_count", "error_rate"])

    assert result["term"].tolist() == ["test_count", "error_rate"]
    assert result["n_observations"].eq(160).all()
    assert result["n_clusters"].eq(80).all()
    assert np.isfinite(
        result[["standardized_coefficient", "standard_error", "adjusted_odds_ratio", "p_value"]]
    ).all().all()
    assert result.set_index("term").loc["test_count", "standardized_coefficient"] > 0


def test_clustered_glm_fits_each_checkpoint_separately() -> None:
    frame = _glm_frame()
    frame = pd.concat(
        [frame.assign(checkpoint=3), frame.assign(checkpoint=5)], ignore_index=True
    )

    result = fit_clustered_glm(frame, ["test_count"])

    assert result["checkpoint"].tolist() == [3, 5]
    assert result["n_observations"].eq(160).all()


def test_clustered_glm_marks_constant_features_non_estimable() -> None:
    frame = _glm_frame().assign(constant_feature=0.0)

    result = fit_clustered_glm(frame, ["test_count", "constant_feature"])

    varying = result.set_index("term").loc["test_count"]
    constant = result.set_index("term").loc["constant_feature"]
    assert bool(varying["estimable"])
    assert not bool(constant["estimable"])
    assert constant["p_value"] == 1.0
    assert constant[
        ["standardized_coefficient", "standard_error", "adjusted_odds_ratio", "ci_lower", "ci_upper"]
    ].isna().all()


def _cluster_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "instance_id": np.repeat(["a", "b", "c", "d"], 2),
            "resolved": np.repeat([0, 0, 1, 1], 2),
            "value": [0, 1, 1, 2, 4, 5, 5, 6],
        }
    )


def test_cluster_bootstrap_is_deterministic_for_named_statistics() -> None:
    statistic = lambda sample: {"mean": sample["value"].mean(), "maximum": sample["value"].max()}

    first = cluster_bootstrap(_cluster_frame(), statistic, n_resamples=50, random_state=9)
    second = cluster_bootstrap(_cluster_frame(), statistic, n_resamples=50, random_state=9)

    pdt.assert_frame_equal(first, second)
    assert first["term"].tolist() == ["maximum", "mean"]
    assert first["n_resamples"].eq(50).all()
    assert (first["ci_lower"] <= first["estimate"]).all()
    assert (first["estimate"] <= first["ci_upper"]).all()


def test_vectorized_mean_contrast_bootstrap_matches_generic_bootstrap() -> None:
    frame = pd.DataFrame(
        {
            "instance_id": np.repeat(["a", "b", "c", "d"], 4),
            "resolved": [0, 0, 1, 1] * 4,
            "first": np.arange(16, dtype=float),
            "second": [np.nan, *np.linspace(1.0, 15.0, 15)],
        }
    )
    expected_rows = []
    for feature in ("first", "second"):
        expected = cluster_bootstrap(
            frame,
            lambda sample, column=feature: mean_outcome_contrast(
                sample, value_column=column
            ),
            n_resamples=50,
            random_state=9,
        )
        expected.insert(0, "feature", feature)
        expected_rows.append(expected)
    expected = pd.concat(expected_rows, ignore_index=True)

    result = cluster_bootstrap_mean_outcome_contrasts(
        frame,
        ["first", "second"],
        n_resamples=50,
        random_state=9,
    )

    pdt.assert_frame_equal(result, expected, check_exact=False, rtol=1e-12, atol=1e-12)


def test_grouped_label_permutation_moves_whole_cluster_labels() -> None:
    frame = _cluster_frame()
    permuted = permute_grouped_labels(
        frame, random_state=3, label_column="resolved", group_column="instance_id"
    )

    assert permuted.groupby("instance_id")["resolved"].nunique().eq(1).all()
    assert sorted(permuted.drop_duplicates("instance_id")["resolved"]) == [0, 0, 1, 1]
    pdt.assert_series_equal(permuted["value"], frame["value"])


def test_grouped_permutation_test_is_deterministic() -> None:
    statistic = lambda sample: (
        sample.loc[sample["resolved"] == 1, "value"].mean()
        - sample.loc[sample["resolved"] == 0, "value"].mean()
    )

    first = grouped_permutation_test(
        _cluster_frame(), statistic, n_permutations=99, random_state=4
    )
    second = grouped_permutation_test(
        _cluster_frame(), statistic, n_permutations=99, random_state=4
    )

    pdt.assert_frame_equal(first, second)
    assert 0 < first.loc[0, "p_value"] <= 1
    assert first.loc[0, "n_permutations"] == 99


def test_grouped_label_permutation_moves_varying_profiles_as_whole_blocks() -> None:
    frame = _cluster_frame()
    frame.loc[1, "resolved"] = 1

    permuted = permute_grouped_labels(frame, rng=np.random.default_rng(1))

    original_profiles = sorted(
        tuple(group["resolved"]) for _, group in frame.groupby("instance_id", sort=True)
    )
    permuted_profiles = sorted(
        tuple(group["resolved"]) for _, group in permuted.groupby("instance_id", sort=True)
    )
    assert permuted_profiles == original_profiles
