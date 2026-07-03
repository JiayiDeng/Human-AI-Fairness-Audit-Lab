"""Monitoring and mitigation comparison controls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit import config
from hai_audit.counterfactuals import DIRECT_INPUT_SUITE, END_TO_END_SUITE
from hai_audit.metrics import binary_classification_metrics, group_metrics


def _principal_tpr_gap(frame: pd.DataFrame, decision_col: str) -> float:
    group_frame = group_metrics(frame, "intersection_group", decision_col, "model_score")
    supported = group_frame[group_frame["support_warning"] == "supported"]
    candidate = supported if not supported.empty else group_frame
    return float(candidate["recall_tpr"].max() - candidate["recall_tpr"].min())


def monitoring_report(
    baseline_decisions: pd.DataFrame,
    current_decisions: pd.DataFrame,
    baseline_counterfactual_summary: pd.DataFrame,
    current_counterfactual_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compare approved baseline with a simulated current monitoring batch."""
    baseline = baseline_decisions[baseline_decisions["model_version"] == config.MODEL_V2].copy()
    current = current_decisions[current_decisions["model_version"] == config.MODEL_V2].copy()
    base_metrics = binary_classification_metrics(
        baseline["qualified_outcome"], baseline["model_recommendation"], baseline["model_score"]
    )
    current_metrics = binary_classification_metrics(
        current["qualified_outcome"], current["model_recommendation"], current["model_score"]
    )
    base_gap = _principal_tpr_gap(baseline, "model_recommendation")
    current_gap = _principal_tpr_gap(current, "model_recommendation")
    base_missing = float((baseline["missingness_pattern"] != "Complete").mean())
    current_missing = float((current["missingness_pattern"] != "Complete").mean())
    population_shift = _max_population_share_shift(
        baseline, current, ["gender_group", "race_ethnicity_group", "age_band"]
    )
    feature_shift = _max_feature_mean_shift_sd(
        baseline,
        current,
        [
            "years_relevant_experience",
            "technical_work_sample",
            "structured_problem_solving",
            "communication_rubric",
            "domain_knowledge",
            "resume_completeness",
        ],
    )
    base_override = float(baseline["override_flag"].mean())
    current_override = float(current["override_flag"].mean())
    base_escalation = float(baseline["escalation_flag"].mean())
    current_escalation = float(current["escalation_flag"].mean())
    current_support = (
        current.groupby("intersection_group")["qualified_outcome"]
        .agg(["size", "sum"])
        .rename(columns={"size": "n", "sum": "positive_outcomes"})
    )
    current_support_violations = int(
        (
            (current_support["n"] < config.MIN_GROUP_N)
            | (current_support["positive_outcomes"] < config.MIN_POSITIVE_OUTCOMES)
        ).sum()
    )

    baseline_direct_flip = _suite_v2_flip(baseline_counterfactual_summary, DIRECT_INPUT_SUITE)
    current_direct_flip = _suite_v2_flip(current_counterfactual_summary, DIRECT_INPUT_SUITE)
    baseline_e2e_flip = _suite_v2_flip(baseline_counterfactual_summary, END_TO_END_SUITE)
    current_e2e_flip = _suite_v2_flip(current_counterfactual_summary, END_TO_END_SUITE)
    base_prevalence = base_metrics["positive_outcomes"] / base_metrics["n"]
    current_prevalence = current_metrics["positive_outcomes"] / current_metrics["n"]

    checks = [
        {
            "check": "overall_accuracy_degradation",
            "baseline": base_metrics["accuracy"],
            "current": current_metrics["accuracy"],
            "change": current_metrics["accuracy"] - base_metrics["accuracy"],
            "threshold": -config.MONITORING_THRESHOLDS["accuracy_degradation"],
            "status": "warn"
            if current_metrics["accuracy"] - base_metrics["accuracy"]
            < -config.MONITORING_THRESHOLDS["accuracy_degradation"]
            else "within_configured_range",
        },
        {
            "check": "intersectional_tpr_gap_increase",
            "baseline": base_gap,
            "current": current_gap,
            "change": current_gap - base_gap,
            "threshold": config.MONITORING_THRESHOLDS["tpr_gap_increase"],
            "status": "warn"
            if current_gap - base_gap > config.MONITORING_THRESHOLDS["tpr_gap_increase"]
            else "within_configured_range",
        },
        {
            "check": "brier_score_degradation",
            "baseline": base_metrics["brier_score"],
            "current": current_metrics["brier_score"],
            "change": current_metrics["brier_score"] - base_metrics["brier_score"],
            "threshold": config.MONITORING_THRESHOLDS["brier_degradation"],
            "status": "warn"
            if current_metrics["brier_score"] - base_metrics["brier_score"]
            > config.MONITORING_THRESHOLDS["brier_degradation"]
            else "within_configured_range",
        },
        {
            "check": "material_missingness_increase",
            "baseline": base_missing,
            "current": current_missing,
            "change": current_missing - base_missing,
            "threshold": config.MONITORING_THRESHOLDS["missingness_increase"],
            "status": "warn"
            if current_missing - base_missing > config.MONITORING_THRESHOLDS["missingness_increase"]
            else "within_configured_range",
        },
        {
            "check": "direct_input_counterfactual_flip_rate_increase",
            "baseline": baseline_direct_flip,
            "current": current_direct_flip,
            "change": current_direct_flip - baseline_direct_flip,
            "threshold": config.MONITORING_THRESHOLDS["counterfactual_flip_rate_increase"],
            "status": "warn"
            if current_direct_flip - baseline_direct_flip
            > config.MONITORING_THRESHOLDS["counterfactual_flip_rate_increase"]
            else "within_configured_range",
        },
        {
            "check": "end_to_end_counterfactual_flip_rate_increase",
            "baseline": baseline_e2e_flip,
            "current": current_e2e_flip,
            "change": current_e2e_flip - baseline_e2e_flip,
            "threshold": config.MONITORING_THRESHOLDS["counterfactual_flip_rate_increase"],
            "status": "warn"
            if current_e2e_flip - baseline_e2e_flip
            > config.MONITORING_THRESHOLDS["counterfactual_flip_rate_increase"]
            else "within_configured_range",
        },
        {
            "check": "population_share_shift",
            "baseline": 0.0,
            "current": population_shift,
            "change": population_shift,
            "threshold": config.MONITORING_THRESHOLDS["population_share_shift"],
            "status": "warn"
            if population_shift > config.MONITORING_THRESHOLDS["population_share_shift"]
            else "within_configured_range",
        },
        {
            "check": "feature_mean_shift_sd",
            "baseline": 0.0,
            "current": feature_shift,
            "change": feature_shift,
            "threshold": config.MONITORING_THRESHOLDS["feature_mean_shift_sd"],
            "status": "warn"
            if feature_shift > config.MONITORING_THRESHOLDS["feature_mean_shift_sd"]
            else "within_configured_range",
        },
        {
            "check": "outcome_prevalence_shift",
            "baseline": base_prevalence,
            "current": current_prevalence,
            "change": current_prevalence - base_prevalence,
            "threshold": config.MONITORING_THRESHOLDS["outcome_prevalence_shift"],
            "status": "warn"
            if abs(current_prevalence - base_prevalence)
            > config.MONITORING_THRESHOLDS["outcome_prevalence_shift"]
            else "within_configured_range",
        },
        {
            "check": "selection_rate_shift",
            "baseline": base_metrics["selection_rate"],
            "current": current_metrics["selection_rate"],
            "change": current_metrics["selection_rate"] - base_metrics["selection_rate"],
            "threshold": config.MONITORING_THRESHOLDS["selection_rate_shift"],
            "status": "warn"
            if abs(current_metrics["selection_rate"] - base_metrics["selection_rate"])
            > config.MONITORING_THRESHOLDS["selection_rate_shift"]
            else "within_configured_range",
        },
        {
            "check": "override_rate_shift",
            "baseline": base_override,
            "current": current_override,
            "change": current_override - base_override,
            "threshold": config.MONITORING_THRESHOLDS["override_rate_shift"],
            "status": "warn"
            if abs(current_override - base_override)
            > config.MONITORING_THRESHOLDS["override_rate_shift"]
            else "within_configured_range",
        },
        {
            "check": "escalation_rate_shift",
            "baseline": base_escalation,
            "current": current_escalation,
            "change": current_escalation - base_escalation,
            "threshold": config.MONITORING_THRESHOLDS["escalation_rate_shift"],
            "status": "warn"
            if abs(current_escalation - base_escalation)
            > config.MONITORING_THRESHOLDS["escalation_rate_shift"]
            else "within_configured_range",
        },
        {
            "check": "minimum_intersection_support",
            "baseline": 0,
            "current": current_support_violations,
            "change": current_support_violations,
            "threshold": 0,
            "status": "warn" if current_support_violations > 0 else "within_configured_range",
            "details": (
                f"requires n>={config.MIN_GROUP_N} and "
                f"positive_outcomes>={config.MIN_POSITIVE_OUTCOMES} for each intersection"
            ),
        },
    ]
    check_frame = pd.DataFrame(checks)
    report = {
        "batch": "simulated_current",
        "model_version": config.MODEL_V2,
        "status_counts": check_frame["status"].value_counts().to_dict(),
        "configured_thresholds": config.MONITORING_THRESHOLDS,
        "summary": "Monitoring thresholds are configurable project controls, not universal standards.",
    }
    return check_frame, report


def _suite_v2_flip(summary: pd.DataFrame, suite: str) -> float:
    frame = summary[summary["model_version"] == config.MODEL_V2]
    if "counterfactual_suite" in frame.columns:
        frame = frame[frame["counterfactual_suite"] == suite]
    return float(frame["recommendation_flip_rate"].mean())


def _max_population_share_shift(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
) -> float:
    shifts = []
    for column in columns:
        base_share = baseline[column].value_counts(normalize=True)
        current_share = current[column].value_counts(normalize=True)
        index = base_share.index.union(current_share.index)
        shift = (
            current_share.reindex(index, fill_value=0) - base_share.reindex(index, fill_value=0)
        ).abs()
        shifts.append(float(shift.max()))
    return max(shifts) if shifts else 0.0


def _max_feature_mean_shift_sd(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
) -> float:
    shifts = []
    for column in columns:
        sd = float(baseline[column].std())
        if sd == 0:
            continue
        shifts.append(float(abs(current[column].mean() - baseline[column].mean()) / sd))
    return max(shifts) if shifts else 0.0


def mitigation_comparison(variant_scores: pd.DataFrame) -> pd.DataFrame:
    """Summarize performance, disparity, calibration proxy, and workload by mitigation variant."""
    rows = []
    for variant, frame in variant_scores.groupby("mitigation_variant"):
        metrics = binary_classification_metrics(
            frame["qualified_outcome"], frame["model_recommendation"], frame["model_score"]
        )
        group_frame = group_metrics(
            frame, "intersection_group", "model_recommendation", "model_score"
        )
        supported = group_frame[group_frame["support_warning"] == "supported"]
        candidate = supported if not supported.empty else group_frame
        largest_tpr_gap = float(candidate["recall_tpr"].max() - candidate["recall_tpr"].min())
        largest_fpr_gap = float(
            candidate["false_positive_rate"].max() - candidate["false_positive_rate"].min()
        )
        rows.append(
            {
                "mitigation_variant": variant,
                "accuracy": metrics["accuracy"],
                "selection_rate": metrics["selection_rate"],
                "brier_score": metrics["brier_score"],
                "largest_supported_tpr_gap": largest_tpr_gap,
                "largest_supported_fpr_gap": largest_fpr_gap,
                "review_workload_rate": float(
                    np.abs(frame["model_score"] - config.DEFAULT_THRESHOLD).le(0.08).mean()
                ),
                "residual_risk": _residual_risk_label(variant),
            }
        )
    order = {name: idx for idx, name in enumerate(config.MITIGATION_VARIANTS)}
    result = pd.DataFrame(rows)
    result["_order"] = result["mitigation_variant"].map(order).fillna(99)
    return result.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def _residual_risk_label(variant: str) -> str:
    labels = {
        "v1_baseline": "Proxy sensitivity and calibration differences remain visible.",
        "proxy_removal": "Missingness and workflow anchoring still require controls.",
        "missing_data_improvement": "Identity-adjacent proxy sensitivity is only partly reduced.",
        "score_calibration": "Calibration does not by itself resolve selection-rate gaps.",
        "uncertainty_escalation_band": "Workload increases and oversight quality still matters.",
        "v2_combined_mitigation": "Residual small-group uncertainty remains; monitor continuously.",
    }
    return labels.get(variant, "Residual risk requires review.")
