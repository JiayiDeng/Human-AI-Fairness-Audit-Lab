from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit.uncertainty import (
    add_uncertainty_intervals,
    bootstrap_supported_tpr_gap_change,
    bootstrap_group_gap,
    stratified_bootstrap_sample,
    supported_max_min_gap,
)


def test_stratified_bootstrap_sample_preserves_outcome_counts() -> None:
    frame = pd.DataFrame(
        {
            "qualified_outcome": [1, 1, 1, 0, 0],
            "decision": [1, 0, 1, 0, 1],
        }
    )
    rng = np.random.default_rng(123)
    sample = stratified_bootstrap_sample(frame, rng)
    assert len(sample) == len(frame)
    pd.testing.assert_series_equal(
        sample["qualified_outcome"].value_counts().sort_index(),
        frame["qualified_outcome"].value_counts().sort_index(),
        check_names=False,
    )


def test_bootstrap_gap_is_reproducible(decisions: pd.DataFrame) -> None:
    frame = decisions[decisions["model_version"] == "v1_baseline"]
    first = bootstrap_group_gap(
        frame,
        "gender_group",
        "Woman",
        "Man",
        "model_recommendation",
        "selection_rate",
        n_replicates=30,
    )
    second = bootstrap_group_gap(
        frame,
        "gender_group",
        "Woman",
        "Man",
        "model_recommendation",
        "selection_rate",
        n_replicates=30,
    )
    assert first == second
    assert np.isfinite(first["ci_low"])
    assert np.isfinite(first["ci_high"])


def test_bootstrap_ratio_returns_finite_interval(decisions: pd.DataFrame) -> None:
    frame = decisions[decisions["model_version"] == "v1_baseline"]
    result = bootstrap_group_gap(
        frame,
        "race_ethnicity_group",
        "Black",
        "White",
        "model_recommendation",
        "selection_rate",
        ratio=True,
        n_replicates=30,
    )
    assert np.isfinite(result["estimate"])


def test_add_uncertainty_intervals_adds_expected_columns(decisions: pd.DataFrame) -> None:
    from hai_audit.metrics import all_group_metrics

    base = all_group_metrics(decisions).head(4)
    result = add_uncertainty_intervals(decisions, base, n_replicates=10)
    assert "selection_rate_difference_ci_low" in result.columns
    assert "selection_rate_ratio_ci_high" in result.columns
    assert "tpr_difference_ci_high" in result.columns
    assert "tpr_ratio_ci_low" in result.columns


def test_supported_max_min_gap_is_nonnegative(decisions: pd.DataFrame) -> None:
    frame = decisions[decisions["model_version"] == "v1_baseline"]
    assert supported_max_min_gap(frame) >= 0


def test_bootstrap_supported_tpr_gap_change_is_reproducible(decisions: pd.DataFrame) -> None:
    first = bootstrap_supported_tpr_gap_change(decisions, n_replicates=20)
    second = bootstrap_supported_tpr_gap_change(decisions, n_replicates=20)
    pd.testing.assert_frame_equal(first, second)
    assert set(first["metric"]) == {
        "v1_supported_max_min_tpr_gap",
        "v2_supported_max_min_tpr_gap",
        "v1_minus_v2_supported_tpr_gap_change",
    }
