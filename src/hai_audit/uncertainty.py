"""Deterministic bootstrap uncertainty intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit import config
from hai_audit.metrics import safe_divide


def _metric_value(df: pd.DataFrame, decision_col: str, metric: str) -> float:
    y = df["qualified_outcome"].to_numpy(dtype=int)
    pred = df[decision_col].to_numpy(dtype=int)
    positives = y == 1
    negatives = y == 0
    if metric == "selection_rate":
        return float(pred.mean())
    if metric == "tpr":
        return safe_divide(float((pred[positives] == 1).sum()), float(positives.sum()))
    if metric == "fpr":
        return safe_divide(float((pred[negatives] == 1).sum()), float(negatives.sum()))
    if metric == "fnr":
        return safe_divide(float((pred[positives] == 0).sum()), float(positives.sum()))
    raise ValueError(f"Unsupported bootstrap metric: {metric}")


def bootstrap_group_gap(
    df: pd.DataFrame,
    group_col: str,
    target_group: str,
    reference_group: str,
    decision_col: str,
    metric: str,
    *,
    ratio: bool = False,
    n_replicates: int = config.BOOTSTRAP_REPLICATES,
    seed: int = config.CANONICAL_SEED,
) -> dict[str, float]:
    """Bootstrap a target-vs-reference group difference or ratio."""
    target = df[df[group_col].astype(str) == str(target_group)]
    reference = df[df[group_col].astype(str) == str(reference_group)]
    if target.empty or reference.empty:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_replicates):
        target_sample = target.sample(
            len(target), replace=True, random_state=int(rng.integers(1e9))
        )
        reference_sample = reference.sample(
            len(reference), replace=True, random_state=int(rng.integers(1e9))
        )
        target_value = _metric_value(target_sample, decision_col, metric)
        reference_value = _metric_value(reference_sample, decision_col, metric)
        estimate = (
            safe_divide(target_value, reference_value) if ratio else target_value - reference_value
        )
        estimates.append(estimate)
    point_target = _metric_value(target, decision_col, metric)
    point_reference = _metric_value(reference, decision_col, metric)
    point = safe_divide(point_target, point_reference) if ratio else point_target - point_reference
    finite = np.array([value for value in estimates if np.isfinite(value)])
    if finite.size == 0:
        return {"estimate": point, "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "estimate": float(point),
        "ci_low": float(np.quantile(finite, 0.025)),
        "ci_high": float(np.quantile(finite, 0.975)),
    }


def add_uncertainty_intervals(
    decisions: pd.DataFrame,
    group_metrics: pd.DataFrame,
    *,
    n_replicates: int = config.BOOTSTRAP_REPLICATES,
) -> pd.DataFrame:
    """Add deterministic intervals for selection-rate difference and TPR difference."""
    rows = []
    for _, row in group_metrics.iterrows():
        mode = row["decision_mode"]
        attribute = row["attribute"]
        group = row["group"]
        reference = row["reference_group"]
        if mode == "human_only":
            frame = decisions[decisions["model_version"] == config.MODEL_V1].copy()
            decision_col = "human_final_decision"
        elif mode.startswith("model_only_"):
            version = row["model_version"]
            frame = decisions[decisions["model_version"] == version].copy()
            decision_col = "model_recommendation"
        else:
            version = row["model_version"]
            frame = decisions[decisions["model_version"] == version].copy()
            decision_col = "assisted_final_decision"
        selection = bootstrap_group_gap(
            frame,
            attribute,
            group,
            reference,
            decision_col,
            "selection_rate",
            n_replicates=n_replicates,
        )
        selection_ratio = bootstrap_group_gap(
            frame,
            attribute,
            group,
            reference,
            decision_col,
            "selection_rate",
            ratio=True,
            n_replicates=n_replicates,
            seed=config.CANONICAL_SEED + 7,
        )
        tpr = bootstrap_group_gap(
            frame,
            attribute,
            group,
            reference,
            decision_col,
            "tpr",
            n_replicates=n_replicates,
            seed=config.CANONICAL_SEED + 13,
        )
        tpr_ratio = bootstrap_group_gap(
            frame,
            attribute,
            group,
            reference,
            decision_col,
            "tpr",
            ratio=True,
            n_replicates=n_replicates,
            seed=config.CANONICAL_SEED + 19,
        )
        updated = row.to_dict()
        updated["selection_rate_difference_ci_low"] = selection["ci_low"]
        updated["selection_rate_difference_ci_high"] = selection["ci_high"]
        updated["selection_rate_ratio_ci_low"] = selection_ratio["ci_low"]
        updated["selection_rate_ratio_ci_high"] = selection_ratio["ci_high"]
        updated["tpr_difference_ci_low"] = tpr["ci_low"]
        updated["tpr_difference_ci_high"] = tpr["ci_high"]
        updated["tpr_ratio_ci_low"] = tpr_ratio["ci_low"]
        updated["tpr_ratio_ci_high"] = tpr_ratio["ci_high"]
        rows.append(updated)
    return pd.DataFrame(rows)
