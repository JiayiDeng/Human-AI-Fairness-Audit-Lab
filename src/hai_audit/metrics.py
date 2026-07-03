"""Fairness and performance metrics for synthetic decision workflows."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hai_audit import config


def safe_divide(numerator: float, denominator: float) -> float:
    """Return a finite division result or NaN when the denominator is zero."""
    if denominator == 0 or math.isnan(denominator):
        return float("nan")
    return float(numerator / denominator)


def support_warning(n: int, positives: int) -> str:
    """Return a plain-language support warning label."""
    warnings = []
    if n < config.MIN_GROUP_N:
        warnings.append(f"n<{config.MIN_GROUP_N}")
    if positives < config.MIN_POSITIVE_OUTCOMES:
        warnings.append(f"positives<{config.MIN_POSITIVE_OUTCOMES}")
    return "; ".join(warnings) if warnings else "supported"


def binary_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute binary performance metrics with explicit zero-division handling."""
    y_true_array = np.asarray(y_true).astype(int)
    y_pred_array = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_array, y_pred_array, labels=[0, 1]).ravel()
    metrics = {
        "n": float(len(y_true_array)),
        "positive_outcomes": float(y_true_array.sum()),
        "selection_rate": float(y_pred_array.mean()),
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "precision": float(precision_score(y_true_array, y_pred_array, zero_division=0)),
        "recall_tpr": float(recall_score(y_true_array, y_pred_array, zero_division=0)),
        "false_positive_rate": safe_divide(fp, fp + tn),
        "false_negative_rate": safe_divide(fn, fn + tp),
        "specificity": safe_divide(tn, tn + fp),
        "negative_predictive_value": safe_divide(tn, tn + fn),
    }
    if y_score is not None:
        score = np.clip(np.asarray(y_score).astype(float), 0.001, 0.999)
        if len(np.unique(y_true_array)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true_array, score))
            metrics["log_loss"] = float(log_loss(y_true_array, score, labels=[0, 1]))
        else:
            metrics["roc_auc"] = float("nan")
            metrics["log_loss"] = float("nan")
        metrics["brier_score"] = float(brier_score_loss(y_true_array, score))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["log_loss"] = float("nan")
        metrics["brier_score"] = float("nan")
    return metrics


def decision_mode_frames(decisions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return one frame per decision mode with normalized columns."""
    frames: dict[str, pd.DataFrame] = {}
    first_version = decisions[decisions["model_version"] == config.MODEL_V1].copy()
    human = first_version.copy()
    human["decision"] = human["human_final_decision"]
    human["score"] = np.nan
    human["score_is_probability"] = False
    human["decision_mode"] = "human_only"
    frames["human_only"] = human

    for version in config.MODEL_VERSIONS:
        subset = decisions[decisions["model_version"] == version].copy()
        model = subset.copy()
        model["decision"] = model["model_recommendation"]
        model["score"] = model["model_score"]
        model["score_is_probability"] = True
        model["decision_mode"] = f"model_only_{version}"
        frames[f"model_only_{version}"] = model

        assisted = subset.copy()
        assisted["decision"] = assisted["assisted_policy_decision"]
        assisted["score"] = np.nan
        assisted["score_is_probability"] = False
        assisted["decision_mode"] = f"assisted_{version}"
        frames[f"assisted_{version}"] = assisted
    return frames


def overall_metrics(decisions: pd.DataFrame) -> pd.DataFrame:
    """Compute overall metrics for all decision modes."""
    rows = []
    for mode, frame in decision_mode_frames(decisions).items():
        score = frame["score"] if bool(frame["score_is_probability"].all()) else None
        values = binary_classification_metrics(frame["qualified_outcome"], frame["decision"], score)
        values["decision_mode"] = mode
        values["model_version"] = (
            frame["model_version"].iloc[0] if mode != "human_only" else "not_applicable"
        )
        rows.append(values)
    return pd.DataFrame(rows)


def group_metrics(
    df: pd.DataFrame,
    group_col: str,
    decision_col: str,
    score_col: str | None = None,
    outcome_col: str = "qualified_outcome",
) -> pd.DataFrame:
    """Compute group metrics and reference-group differences for one grouping column."""
    rows = []
    for group_value, group_df in df.groupby(group_col, dropna=False):
        values = binary_classification_metrics(
            group_df[outcome_col],
            group_df[decision_col],
            group_df[score_col] if score_col else None,
        )
        values["attribute"] = group_col
        values["group"] = str(group_value)
        values["support_warning"] = support_warning(
            int(values["n"]), int(values["positive_outcomes"])
        )
        rows.append(values)
    result = pd.DataFrame(rows)
    reference_idx = result["selection_rate"].idxmax()
    reference = result.loc[reference_idx]
    result["reference_group"] = str(reference["group"])
    for metric in ["selection_rate", "recall_tpr", "false_positive_rate", "false_negative_rate"]:
        ref_value = float(reference[metric])
        result[f"{metric}_difference"] = result[metric] - ref_value
        result[f"{metric}_ratio"] = result[metric].map(
            lambda value, ref_value=ref_value: safe_divide(value, ref_value)
        )
    result["four_fifths_diagnostic"] = result["selection_rate_ratio"] < 0.80
    return result.sort_values(["attribute", "group"]).reset_index(drop=True)


def all_group_metrics(decisions: pd.DataFrame) -> pd.DataFrame:
    """Compute subgroup and intersectional metrics for every decision mode."""
    rows = []
    attributes = config.PROTECTED_ATTRIBUTES + [config.INTERSECTION_ATTRIBUTE]
    for mode, frame in decision_mode_frames(decisions).items():
        for attribute in attributes:
            score_col = "score" if bool(frame["score_is_probability"].all()) else None
            metrics = group_metrics(frame, attribute, "decision", score_col)
            metrics["decision_mode"] = mode
            metrics["model_version"] = (
                frame["model_version"].iloc[0] if mode != "human_only" else "not_applicable"
            )
            rows.append(metrics)
    return pd.concat(rows, ignore_index=True)


def largest_gap(group_metric_frame: pd.DataFrame, metric: str) -> pd.Series:
    """Return the row with the largest absolute difference for a metric."""
    diff_col = f"{metric}_difference"
    supported = group_metric_frame[group_metric_frame["support_warning"] == "supported"]
    candidate = supported if not supported.empty else group_metric_frame
    return candidate.loc[candidate[diff_col].abs().idxmax()]


def fairlearn_metric_frame(
    df: pd.DataFrame,
    sensitive_feature: str,
    decision_col: str,
    outcome_col: str = "qualified_outcome",
) -> MetricFrame:
    """Return a Fairlearn MetricFrame for critical metric agreement checks."""
    metrics: dict[str, Callable] = {
        "selection_rate": selection_rate,
        "true_positive_rate": true_positive_rate,
        "false_positive_rate": false_positive_rate,
    }
    return MetricFrame(
        metrics=metrics,
        y_true=df[outcome_col],
        y_pred=df[decision_col],
        sensitive_features=df[sensitive_feature],
    )


def threshold_curve(
    decisions: pd.DataFrame,
    group_col: str = "intersection_group",
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compute threshold tradeoff metrics for model v1 and v2."""
    thresholds = thresholds or config.THRESHOLD_GRID
    rows = []
    for version in config.MODEL_VERSIONS:
        frame = decisions[decisions["model_version"] == version].copy()
        for threshold in thresholds:
            pred = (frame["model_score"] >= threshold).astype(int)
            overall = binary_classification_metrics(
                frame["qualified_outcome"], pred, frame["model_score"]
            )
            temp = frame.assign(threshold_decision=pred)
            by_group = group_metrics(temp, group_col, "threshold_decision", "model_score")
            supported = by_group[by_group["support_warning"] == "supported"]
            candidate = supported if not supported.empty else by_group
            tpr_gap = candidate["recall_tpr"].max() - candidate["recall_tpr"].min()
            fpr_gap = (
                candidate["false_positive_rate"].max() - candidate["false_positive_rate"].min()
            )
            selection_ratio = candidate["selection_rate"].min() / candidate["selection_rate"].max()
            rows.append(
                {
                    "model_version": version,
                    "threshold": threshold,
                    "accuracy": overall["accuracy"],
                    "precision": overall["precision"],
                    "recall_tpr": overall["recall_tpr"],
                    "selection_rate": overall["selection_rate"],
                    "false_positive_rate": overall["false_positive_rate"],
                    "false_negative_rate": overall["false_negative_rate"],
                    "largest_tpr_gap": tpr_gap,
                    "largest_fpr_gap": fpr_gap,
                    "selection_rate_ratio": selection_ratio,
                    "unstable_group_count": int((by_group["support_warning"] != "supported").sum()),
                    "escalation_workload": float(
                        (np.abs(frame["model_score"] - threshold) <= 0.08).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)
