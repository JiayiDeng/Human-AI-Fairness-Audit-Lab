"""Deterministic bootstrap uncertainty intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit import config
from hai_audit.metrics import safe_divide
from hai_audit.metrics import group_metrics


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


def stratified_bootstrap_sample(
    df: pd.DataFrame,
    rng: np.random.Generator,
    *,
    strata_col: str = "qualified_outcome",
) -> pd.DataFrame:
    """Return a same-size bootstrap sample preserving outcome-stratum counts."""
    if df.empty:
        return df.copy()
    if strata_col not in df.columns:
        return df.iloc[rng.integers(0, len(df), size=len(df))].reset_index(drop=True)

    return _sample_from_strata(_strata_frames(df, strata_col), rng)


def _strata_frames(df: pd.DataFrame, strata_col: str = "qualified_outcome") -> list[pd.DataFrame]:
    return [
        stratum.reset_index(drop=True)
        for _, stratum in df.groupby(strata_col, dropna=False, sort=False)
        if not stratum.empty
    ]


def _sample_from_strata(
    strata: list[pd.DataFrame],
    rng: np.random.Generator,
) -> pd.DataFrame:
    if not strata:
        return pd.DataFrame()
    samples = [stratum.iloc[rng.integers(0, len(stratum), size=len(stratum))] for stratum in strata]
    return pd.concat(samples, ignore_index=True)


def _prediction_strata(
    df: pd.DataFrame,
    decision_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    y = df["qualified_outcome"].to_numpy(dtype=int)
    pred = df[decision_col].to_numpy(dtype=int)
    return pred[y == 1], pred[y == 0]


def _metric_from_prediction_strata(
    positive_pred: np.ndarray,
    negative_pred: np.ndarray,
    metric: str,
) -> float:
    if metric == "selection_rate":
        total = positive_pred.size + negative_pred.size
        if total == 0:
            return float("nan")
        return float((positive_pred.sum() + negative_pred.sum()) / total)
    if metric == "tpr":
        return float(positive_pred.mean()) if positive_pred.size else float("nan")
    if metric == "fpr":
        return float(negative_pred.mean()) if negative_pred.size else float("nan")
    if metric == "fnr":
        return float(1.0 - positive_pred.mean()) if positive_pred.size else float("nan")
    raise ValueError(f"Unsupported bootstrap metric: {metric}")


def _bootstrap_metric_from_prediction_strata(
    positive_pred: np.ndarray,
    negative_pred: np.ndarray,
    metric: str,
    rng: np.random.Generator,
) -> float:
    sampled_positive = (
        positive_pred[rng.integers(0, positive_pred.size, size=positive_pred.size)]
        if positive_pred.size
        else positive_pred
    )
    sampled_negative = (
        negative_pred[rng.integers(0, negative_pred.size, size=negative_pred.size)]
        if negative_pred.size
        else negative_pred
    )
    return _metric_from_prediction_strata(sampled_positive, sampled_negative, metric)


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
    target_positive_pred, target_negative_pred = _prediction_strata(target, decision_col)
    reference_positive_pred, reference_negative_pred = _prediction_strata(reference, decision_col)
    estimates = []
    for _ in range(n_replicates):
        target_value = _bootstrap_metric_from_prediction_strata(
            target_positive_pred,
            target_negative_pred,
            metric,
            rng,
        )
        reference_value = _bootstrap_metric_from_prediction_strata(
            reference_positive_pred,
            reference_negative_pred,
            metric,
            rng,
        )
        estimate = (
            safe_divide(target_value, reference_value) if ratio else target_value - reference_value
        )
        estimates.append(estimate)
    point_target = _metric_from_prediction_strata(
        target_positive_pred,
        target_negative_pred,
        metric,
    )
    point_reference = _metric_from_prediction_strata(
        reference_positive_pred,
        reference_negative_pred,
        metric,
    )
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


def supported_max_min_gap(
    df: pd.DataFrame,
    *,
    group_col: str = "intersection_group",
    decision_col: str = "model_recommendation",
    metric_col: str = "recall_tpr",
) -> float:
    """Return the supported max-min group gap for one decision frame."""
    grouped = group_metrics(df, group_col, decision_col, None)
    supported = grouped[grouped["support_warning"] == "supported"]
    candidate = supported if not supported.empty else grouped
    return float(candidate[metric_col].max() - candidate[metric_col].min())


def bootstrap_supported_tpr_gap_change(
    decisions: pd.DataFrame,
    *,
    n_replicates: int = config.BOOTSTRAP_REPLICATES,
    seed: int = config.CANONICAL_SEED + 101,
) -> pd.DataFrame:
    """Bootstrap supported max-min TPR gaps for v1, v2, and their change."""
    rng = np.random.default_rng(seed)
    applicant_ids = (
        decisions[["applicant_id", "qualified_outcome"]]
        .drop_duplicates()
        .sort_values("applicant_id")
        .reset_index(drop=True)
    )
    strata = _strata_frames(applicant_ids, "qualified_outcome")

    def _gaps(sample_ids: pd.Series) -> tuple[float, float, float]:
        sample_index = pd.DataFrame({"applicant_id": sample_ids.to_numpy()})
        sample = sample_index.merge(decisions, on="applicant_id", how="left")
        v1 = sample[sample["model_version"] == config.MODEL_V1]
        v2 = sample[sample["model_version"] == config.MODEL_V2]
        v1_gap = supported_max_min_gap(v1)
        v2_gap = supported_max_min_gap(v2)
        return v1_gap, v2_gap, v1_gap - v2_gap

    point = _gaps(applicant_ids["applicant_id"])
    estimates = []
    for _ in range(n_replicates):
        sampled_ids = _sample_from_strata(strata, rng)["applicant_id"]
        estimates.append(_gaps(sampled_ids))
    estimate_frame = pd.DataFrame(estimates, columns=["v1_gap", "v2_gap", "gap_change"])
    rows = []
    for idx, metric in enumerate(
        [
            "v1_supported_max_min_tpr_gap",
            "v2_supported_max_min_tpr_gap",
            "v1_minus_v2_supported_tpr_gap_change",
        ]
    ):
        values = estimate_frame.iloc[:, idx].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        rows.append(
            {
                "metric": metric,
                "estimate": point[idx],
                "ci_low": float(np.quantile(finite, 0.025)) if finite.size else float("nan"),
                "ci_high": float(np.quantile(finite, 0.975)) if finite.size else float("nan"),
                "n_replicates": n_replicates,
            }
        )
    return pd.DataFrame(rows)
