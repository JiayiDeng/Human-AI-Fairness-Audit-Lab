from __future__ import annotations

import pandas as pd

from hai_audit.counterfactuals import (
    DIRECT_INPUT_SUITE,
    END_TO_END_SUITE,
    LATENT_PAIR_COLUMNS,
    make_all_counterfactual_inputs,
    make_counterfactual_inputs,
    make_end_to_end_counterfactual_inputs,
    run_counterfactual_tests,
    validate_counterfactual_integrity,
)


def test_counterfactual_pairs_differ_only_declared_field(applicants: pd.DataFrame) -> None:
    pairs = make_counterfactual_inputs(applicants, max_applicants=8)
    integrity = validate_counterfactual_integrity(pairs)
    assert (integrity["status"] == "pass").all()


def test_counterfactual_summary_schema(
    applicants: pd.DataFrame, training_applicants: pd.DataFrame
) -> None:
    _, summary, integrity = run_counterfactual_tests(
        applicants, training_applicants=training_applicants, max_applicants=20
    )
    assert (integrity["status"] == "pass").all()
    assert {
        "counterfactual_suite",
        "counterfactual_suite_label",
        "model_version",
        "counterfactual_dimension",
        "recommendation_flip_rate",
        "mean_absolute_score_change",
    }.issubset(summary.columns)


def test_v1_counterfactual_failures_exceed_v2_on_canonical_data(
    applicants: pd.DataFrame, training_applicants: pd.DataFrame
) -> None:
    _, summary, _ = run_counterfactual_tests(
        applicants, training_applicants=training_applicants, max_applicants=120
    )
    direct = summary[summary["counterfactual_suite"] == DIRECT_INPUT_SUITE]
    v1 = direct[direct["model_version"] == "v1_baseline"]["recommendation_flip_rate"].mean()
    v2 = direct[direct["model_version"] == "v2_mitigated"]["recommendation_flip_rate"].mean()
    assert v1 > v2


def test_all_counterfactual_inputs_include_both_suites(applicants: pd.DataFrame) -> None:
    pairs = make_all_counterfactual_inputs(applicants, max_applicants=5)
    assert set(pairs["counterfactual_suite"]) == {DIRECT_INPUT_SUITE, END_TO_END_SUITE}


def test_end_to_end_pairs_preserve_latent_qualifications(applicants: pd.DataFrame) -> None:
    pairs = make_end_to_end_counterfactual_inputs(applicants, max_applicants=6)
    for _, group in pairs.groupby("counterfactual_id"):
        baseline = group[group["counterfactual_variant"] == "baseline"].iloc[0]
        test = group[group["counterfactual_variant"] == "test"].iloc[0]
        for column in LATENT_PAIR_COLUMNS:
            assert baseline[column] == test[column]


def test_end_to_end_pairs_change_observed_extraction_fields(applicants: pd.DataFrame) -> None:
    pairs = make_end_to_end_counterfactual_inputs(applicants, max_applicants=6)
    integrity = validate_counterfactual_integrity(pairs)
    assert (integrity["status"] == "pass").all()
    assert integrity["observed_extraction_changed"].all()


def test_direct_pairs_do_not_change_observed_extraction_fields(applicants: pd.DataFrame) -> None:
    pairs = make_counterfactual_inputs(applicants, max_applicants=6)
    integrity = validate_counterfactual_integrity(pairs)
    assert not integrity["observed_extraction_changed"].any()
