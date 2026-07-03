from __future__ import annotations

import pandas as pd
import pytest

from hai_audit.calibration import calibration_bins, expected_calibration_error
from hai_audit.metrics import threshold_curve


def test_calibration_bins_known_values() -> None:
    frame = pd.DataFrame({"model_score": [0.1, 0.2, 0.8, 0.9], "qualified_outcome": [0, 0, 1, 1]})
    bins = calibration_bins(frame, n_bins=2)
    assert len(bins) == 2
    assert bins.loc[bins["bin"] == 0, "observed_rate"].iloc[0] == 0
    assert bins.loc[bins["bin"] == 1, "observed_rate"].iloc[0] == 1
    assert "support_warning" in bins.columns


def test_expected_calibration_error_weighted() -> None:
    bins = pd.DataFrame({"n": [2, 2], "abs_error": [0.1, 0.3]})
    assert expected_calibration_error(bins) == pytest.approx(0.2)


def test_threshold_selection_rate_is_nonincreasing(decisions: pd.DataFrame) -> None:
    curve = threshold_curve(decisions, thresholds=[0.2, 0.4, 0.6, 0.8])
    assert "unstable_group_count" in curve.columns
    for _, group in curve.groupby("model_version"):
        rates = group.sort_values("threshold")["selection_rate"].to_list()
        assert rates == sorted(rates, reverse=True)
