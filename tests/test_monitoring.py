from __future__ import annotations

from hai_audit import config
from hai_audit.counterfactuals import run_counterfactual_tests
from hai_audit.data_generation import generate_applicants
from hai_audit.model_simulation import mitigation_scores, score_model_versions_with_training
from hai_audit.monitoring import mitigation_comparison, monitoring_report
from hai_audit.reviewer_simulation import apply_reviewer_decisions


def test_monitoring_report_returns_configured_checks(
    applicants, training_applicants, decisions
) -> None:
    monitoring_applicants = generate_applicants(
        n=200,
        seed=config.CANONICAL_SEED,
        monitoring=True,
    )
    current = apply_reviewer_decisions(
        score_model_versions_with_training(training_applicants, monitoring_applicants)
    )
    _, cf_summary, _ = run_counterfactual_tests(
        applicants, training_applicants=training_applicants, max_applicants=40
    )
    _, current_cf_summary, _ = run_counterfactual_tests(
        monitoring_applicants,
        training_applicants=training_applicants,
        max_applicants=40,
    )
    checks, report = monitoring_report(decisions, current, cf_summary, current_cf_summary)
    assert not checks.empty
    assert "configured_thresholds" in report
    assert {
        "population_share_shift",
        "feature_mean_shift_sd",
        "override_rate_shift",
        "minimum_intersection_support",
        "direct_input_counterfactual_flip_rate_increase",
        "end_to_end_counterfactual_flip_rate_increase",
    }.issubset(set(checks["check"]))
    assert set(checks["status"]) <= {"warn", "within_configured_range"}
    support_check = checks[checks["check"] == "minimum_intersection_support"].iloc[0]
    assert support_check["threshold"] == 0
    assert "positive_outcomes" in support_check["details"]


def test_mitigation_comparison_contains_all_variants(applicants, training_applicants) -> None:
    comparison = mitigation_comparison(
        mitigation_scores(applicants, training_applicants=training_applicants)
    )
    assert set(config.MITIGATION_VARIANTS).issubset(set(comparison["mitigation_variant"]))
    assert comparison["accuracy"].between(0, 1).all()
