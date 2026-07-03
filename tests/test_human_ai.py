from __future__ import annotations

import pandas as pd

from hai_audit import config
from hai_audit.human_ai import (
    disagreement_matrix,
    override_by_confidence,
    override_by_group,
    workflow_summary,
)


def test_override_flags_are_internally_consistent(decisions: pd.DataFrame) -> None:
    expected = decisions["assisted_final_decision"] != decisions["human_initial_decision"]
    assert (decisions["override_flag"] == expected.astype(int)).all()


def test_appropriate_and_harmful_overrides_are_mutually_exclusive(decisions: pd.DataFrame) -> None:
    overlap = decisions["appropriate_override_flag"] & decisions["harmful_override_flag"]
    assert overlap.sum() == 0


def test_assisted_review_score_matches_final_decision_threshold(decisions: pd.DataFrame) -> None:
    expected = (decisions["assisted_review_score"] >= config.DEFAULT_THRESHOLD).astype(int)
    assert (decisions["assisted_final_decision"] == expected).all()


def test_assisted_policy_decision_is_final_decision(decisions: pd.DataFrame) -> None:
    assert (decisions["assisted_policy_decision"] == decisions["assisted_final_decision"]).all()
    assert (decisions["assisted_post_policy_score"] == decisions["assisted_review_score"]).all()
    assert {
        "assisted_pre_policy_score",
        "assisted_policy_decision",
        "assisted_post_policy_score",
    }.issubset(decisions.columns)


def test_workflow_summary_contains_required_modes(decisions: pd.DataFrame) -> None:
    summary = workflow_summary(decisions)
    assert {"human_only", "model_only", "ai_assisted"}.issubset(summary["decision_mode"])
    assert (summary["accuracy"].between(0, 1)).all()
    assert {
        "appropriate_override_share_of_overrides",
        "harmful_override_share_of_overrides",
        "override_rate_all_cases",
        "appropriate_override_rate_all_cases",
        "harmful_override_rate_all_cases",
        "net_corrections_per_100_cases",
        "high_confidence_disagreement_count",
        "incorrect_model_acceptance_among_high_confidence_disagreements",
    }.issubset(summary.columns)


def test_workflow_override_denominators_are_all_case_rates(decisions: pd.DataFrame) -> None:
    summary = workflow_summary(decisions)
    for version in config.MODEL_VERSIONS:
        frame = decisions[decisions["model_version"] == version]
        row = summary[
            (summary["decision_mode"] == "ai_assisted") & (summary["model_version"] == version)
        ].iloc[0]
        assert row["override_rate_all_cases"] == frame["override_flag"].mean()
        assert (
            row["appropriate_override_rate_all_cases"] == frame["appropriate_override_flag"].mean()
        )
        assert row["harmful_override_rate_all_cases"] == frame["harmful_override_flag"].mean()
        net = (
            (frame["appropriate_override_flag"].sum() - frame["harmful_override_flag"].sum())
            / len(frame)
            * 100
        )
        assert row["net_corrections_per_100_cases"] == net


def test_override_by_confidence_has_bins(decisions: pd.DataFrame) -> None:
    result = override_by_confidence(decisions)
    assert not result.empty
    assert result["confidence_bin"].nunique() >= 2
    assert {
        "high_confidence_n",
        "incorrect_high_confidence_acceptance_count",
        "incorrect_high_confidence_acceptance_share_of_bin",
    }.issubset(result.columns)
    high_conf_rows = result[result["high_confidence_n"] > 0]
    assert high_conf_rows["incorrect_high_confidence_acceptance_rate"].between(0, 1).all()


def test_override_by_group_and_disagreement_matrix(decisions: pd.DataFrame) -> None:
    group = override_by_group(decisions)
    matrix = disagreement_matrix(decisions)
    assert not group.empty
    assert {"positive_outcomes", "support_warning"}.issubset(group.columns)
    assert matrix["n"].sum() == len(decisions)
