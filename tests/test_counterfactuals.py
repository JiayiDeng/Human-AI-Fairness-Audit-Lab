from __future__ import annotations

import pandas as pd

from hai_audit.counterfactuals import (
    make_counterfactual_inputs,
    run_counterfactual_tests,
    validate_counterfactual_integrity,
)


def test_counterfactual_pairs_differ_only_declared_field(applicants: pd.DataFrame) -> None:
    pairs = make_counterfactual_inputs(applicants, max_applicants=8)
    integrity = validate_counterfactual_integrity(pairs)
    assert (integrity["status"] == "pass").all()


def test_counterfactual_summary_schema(applicants: pd.DataFrame) -> None:
    _, summary, integrity = run_counterfactual_tests(applicants, max_applicants=20)
    assert (integrity["status"] == "pass").all()
    assert {
        "model_version",
        "counterfactual_dimension",
        "recommendation_flip_rate",
        "mean_absolute_score_change",
    }.issubset(summary.columns)


def test_v1_counterfactual_failures_exceed_v2_on_canonical_data(applicants: pd.DataFrame) -> None:
    _, summary, _ = run_counterfactual_tests(applicants, max_applicants=120)
    v1 = summary[summary["model_version"] == "v1_baseline"]["recommendation_flip_rate"].mean()
    v2 = summary[summary["model_version"] == "v2_mitigated"]["recommendation_flip_rate"].mean()
    assert v1 > v2
