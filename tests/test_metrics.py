from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hai_audit.metrics import (
    all_group_metrics,
    binary_classification_metrics,
    fairlearn_metric_frame,
    group_metrics,
    overall_metrics,
    safe_divide,
    support_warning,
)


def test_safe_divide_handles_zero() -> None:
    assert np.isnan(safe_divide(1, 0))
    assert safe_divide(3, 2) == 1.5


def test_hand_constructed_binary_metrics() -> None:
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 1, 0]
    scores = [0.9, 0.4, 0.7, 0.1]
    metrics = binary_classification_metrics(y_true, y_pred, scores)
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall_tpr"] == 0.5
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["false_negative_rate"] == 0.5
    assert metrics["specificity"] == 0.5


def test_group_selection_difference_and_ratio() -> None:
    frame = pd.DataFrame(
        {
            "qualified_outcome": [1, 1, 0, 0, 1, 0],
            "decision": [1, 1, 1, 0, 0, 0],
            "score": [0.9, 0.8, 0.7, 0.3, 0.4, 0.2],
            "group": ["A", "A", "A", "B", "B", "B"],
        }
    )
    result = group_metrics(frame, "group", "decision", "score")
    row_b = result[result["group"] == "B"].iloc[0]
    assert row_b["reference_group"] == "A"
    assert row_b["selection_rate_difference"] == pytest.approx(-1.0)
    assert row_b["selection_rate_ratio"] == 0


def test_fairlearn_and_independent_selection_agree(decisions: pd.DataFrame) -> None:
    frame = decisions[decisions["model_version"] == "v1_baseline"].copy()
    metric_frame = fairlearn_metric_frame(frame, "gender_group", "model_recommendation")
    independent = group_metrics(frame, "gender_group", "model_recommendation", "model_score")
    for group, value in metric_frame.by_group["selection_rate"].items():
        observed = independent[independent["group"] == group]["selection_rate"].iloc[0]
        assert observed == pytest.approx(value)


def test_support_warning_labels_small_groups() -> None:
    assert support_warning(10, 5) == "n<50; positives<20"
    assert support_warning(100, 10) == "positives<20"
    assert support_warning(100, 30) == "supported"


def test_overall_metrics_include_all_decision_modes(decisions: pd.DataFrame) -> None:
    result = overall_metrics(decisions)
    assert set(result["decision_mode"]) == {
        "human_only",
        "model_only_v1_baseline",
        "assisted_v1_baseline",
        "model_only_v2_mitigated",
        "assisted_v2_mitigated",
    }


def test_probability_metrics_only_apply_to_model_only_decisions(decisions: pd.DataFrame) -> None:
    result = overall_metrics(decisions)
    workflow_rows = result[
        result["decision_mode"].isin(
            ["human_only", "assisted_v1_baseline", "assisted_v2_mitigated"]
        )
    ]
    assert workflow_rows[["roc_auc", "log_loss", "brier_score"]].isna().all().all()
    model_rows = result[result["decision_mode"].str.startswith("model_only")]
    assert model_rows[["roc_auc", "log_loss", "brier_score"]].notna().all().all()


def test_all_group_metrics_include_intersections(decisions: pd.DataFrame) -> None:
    result = all_group_metrics(decisions)
    assert "intersection_group" in set(result["attribute"])
    assert {"selection_rate", "recall_tpr", "false_positive_rate"}.issubset(result.columns)
