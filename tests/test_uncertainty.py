from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit.uncertainty import add_uncertainty_intervals, bootstrap_group_gap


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
