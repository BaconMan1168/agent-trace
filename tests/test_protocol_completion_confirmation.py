import numpy as np
import pandas as pd

from src.protocol_completion.confirmation_models import (
    confounding_demonstration,
    fit_gee_sensitivity,
    fit_interaction_model,
    fit_quadratic_sensitivity,
)


def _confirmation_frame(seed: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    clusters = 100
    size = clusters * 2
    test_count = rng.normal(size=size)
    repetition = rng.normal(size=size)
    context = rng.normal(size=size)
    scaffold = rng.choice(["OpenHands", "SWE-agent"], size)
    model = rng.choice(["MiniMax", "Qwen"], size)
    logits = (
        0.5 * test_count
        - 0.4 * repetition
        + 0.2 * context
        + 0.25 * test_count * (scaffold == "SWE-agent")
        + rng.normal(0, 0.3, size)
    )
    return pd.DataFrame(
        {
            "instance_id": np.repeat([f"task-{index}" for index in range(clusters)], 2),
            "resolved": rng.binomial(1, 1 / (1 + np.exp(-logits))),
            "test_count": test_count,
            "repeated_bigram_rate": repetition,
            "context_actions_before_first_edit": context,
            "n_events_total": rng.integers(3, 100, size),
            "scaffold": scaffold,
            "model_family": model,
            "language": rng.choice(["python", "go"], size),
            "category": rng.choice(["bug", "feature"], size),
        }
    )


def test_interaction_model_reports_modifier_contrast() -> None:
    result = fit_interaction_model(_confirmation_frame(), "test_count", "scaffold")

    assert result["feature"].eq("test_count").all()
    assert result["modifier"].eq("scaffold").all()
    assert np.isfinite(result["interaction_odds_ratio"]).all()


def test_quadratic_and_confounding_models_are_explicit() -> None:
    frame = _confirmation_frame()
    quadratic = fit_quadratic_sensitivity(frame, "test_count")
    confounding = confounding_demonstration(frame, "context_actions_before_first_edit")

    assert quadratic["term"].tolist() == ["test_count", "test_count_squared"]
    assert confounding["model"].tolist() == [
        "naive",
        "task_agent_adjusted",
        "adjusted_plus_final_length_posthoc",
    ]
    assert not bool(
        confounding.loc[
            confounding["model"] == "adjusted_plus_final_length_posthoc", "deployable"
        ].iloc[0]
    )


def test_optional_gee_returns_all_confirmatory_terms() -> None:
    result = fit_gee_sensitivity(
        _confirmation_frame(), ["test_count", "repeated_bigram_rate"]
    )

    assert result["term"].tolist() == ["test_count", "repeated_bigram_rate"]
    assert result["status"].eq("complete").all()
