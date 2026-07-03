from __future__ import annotations

import pandas as pd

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


def test_workflow_summary_contains_required_modes(decisions: pd.DataFrame) -> None:
    summary = workflow_summary(decisions)
    assert {"human_only", "model_only", "ai_assisted"}.issubset(summary["decision_mode"])
    assert (summary["accuracy"].between(0, 1)).all()


def test_override_by_confidence_has_bins(decisions: pd.DataFrame) -> None:
    result = override_by_confidence(decisions)
    assert not result.empty
    assert result["confidence_bin"].nunique() >= 2


def test_override_by_group_and_disagreement_matrix(decisions: pd.DataFrame) -> None:
    group = override_by_group(decisions)
    matrix = disagreement_matrix(decisions)
    assert not group.empty
    assert {"positive_outcomes", "support_warning"}.issubset(group.columns)
    assert matrix["n"].sum() == len(decisions)
