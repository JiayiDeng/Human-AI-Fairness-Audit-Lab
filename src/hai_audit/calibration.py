"""Calibration and threshold analysis helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss


def calibration_bins(
    df: pd.DataFrame,
    score_col: str = "model_score",
    outcome_col: str = "qualified_outcome",
    *,
    group_col: str | None = None,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute reliability-diagram bins overall or by group."""
    frame = df.copy()
    frame["_bin"] = pd.cut(
        frame[score_col],
        bins=np.linspace(0, 1, n_bins + 1),
        include_lowest=True,
        labels=False,
    )
    groupers = ["_bin"] if group_col is None else [group_col, "_bin"]
    rows = []
    for keys, group in frame.groupby(groupers, dropna=False):
        if group.empty:
            continue
        if group_col is None:
            group_value = "Overall"
            bin_id = int(keys[0] if isinstance(keys, tuple) else keys)
        else:
            group_value = str(keys[0])
            bin_id = int(keys[1])
        rows.append(
            {
                "group": group_value,
                "bin": bin_id,
                "bin_low": bin_id / n_bins,
                "bin_high": (bin_id + 1) / n_bins,
                "n": len(group),
                "mean_score": float(group[score_col].mean()),
                "observed_rate": float(group[outcome_col].mean()),
                "abs_error": float(abs(group[score_col].mean() - group[outcome_col].mean())),
                "support_warning": "unstable_bin_n<30" if len(group) < 30 else "supported",
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(bins: pd.DataFrame) -> float:
    """Compute expected calibration error from reliability bins."""
    total = bins["n"].sum()
    if total == 0:
        return float("nan")
    return float((bins["n"] * bins["abs_error"]).sum() / total)


def calibration_summary(
    decisions: pd.DataFrame,
    group_col: str = "race_ethnicity_group",
) -> pd.DataFrame:
    """Return Brier score and ECE overall and by selected group for each model version."""
    rows = []
    for version, frame in decisions.groupby("model_version"):
        overall_bins = calibration_bins(frame)
        rows.append(
            {
                "model_version": version,
                "grouping": "Overall",
                "group": "Overall",
                "n": len(frame),
                "brier_score": float(
                    brier_score_loss(frame["qualified_outcome"], frame["model_score"])
                ),
                "expected_calibration_error": expected_calibration_error(overall_bins),
            }
        )
        for group, group_df in frame.groupby(group_col):
            bins = calibration_bins(group_df)
            rows.append(
                {
                    "model_version": version,
                    "grouping": group_col,
                    "group": str(group),
                    "n": len(group_df),
                    "brier_score": float(
                        brier_score_loss(group_df["qualified_outcome"], group_df["model_score"])
                    ),
                    "expected_calibration_error": expected_calibration_error(bins),
                }
            )
    return pd.DataFrame(rows)
