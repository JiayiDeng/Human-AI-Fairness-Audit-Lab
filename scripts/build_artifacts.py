"""Build precomputed audit artifacts and generated documentation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from hai_audit import config  # noqa: E402
from hai_audit.calibration import calibration_bins, calibration_summary  # noqa: E402
from hai_audit.counterfactuals import run_counterfactual_tests  # noqa: E402
from hai_audit.human_ai import (  # noqa: E402
    disagreement_matrix,
    override_by_confidence,
    override_by_group,
    workflow_summary,
)
from hai_audit.metrics import all_group_metrics, overall_metrics, threshold_curve  # noqa: E402
from hai_audit.model_simulation import mitigation_scores  # noqa: E402
from hai_audit.monitoring import mitigation_comparison, monitoring_report  # noqa: E402
from hai_audit.reporting import build_headline_metrics, write_documentation, write_json  # noqa: E402
from hai_audit.uncertainty import (  # noqa: E402
    add_uncertainty_intervals,
    bootstrap_supported_tpr_gap_change,
)
from hai_audit.validation import run_sql_checks, validate_counterfactual_pairs  # noqa: E402


def _ensure_inputs() -> None:
    if not (config.PROCESSED_DIR / "decisions.csv").exists():
        raise SystemExit("Run python scripts/generate_demo_data.py before building artifacts.")


def main() -> None:
    _ensure_inputs()
    for directory in [config.METRICS_DIR, config.REPORTS_DIR, config.FIGURES_DIR, config.DOCS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    training_applicants = pd.read_csv(config.RAW_SYNTHETIC_DIR / "training_applicants.csv")
    validation_applicants = pd.read_csv(config.RAW_SYNTHETIC_DIR / "validation_applicants.csv")
    applicants = pd.read_csv(config.RAW_SYNTHETIC_DIR / "applicants.csv")
    monitoring_applicants = pd.read_csv(config.RAW_SYNTHETIC_DIR / "monitoring_applicants.csv")
    decisions = pd.read_csv(config.PROCESSED_DIR / "decisions.csv")
    validation_decisions = pd.read_csv(config.PROCESSED_DIR / "validation_decisions.csv")
    monitoring_decisions = pd.read_csv(config.PROCESSED_DIR / "monitoring_decisions.csv")
    data_dictionary = pd.read_csv(config.REPORTS_DIR / "data_dictionary.csv")

    overall = overall_metrics(decisions)
    groups = all_group_metrics(decisions)
    groups = add_uncertainty_intervals(decisions, groups)
    gap_uncertainty = bootstrap_supported_tpr_gap_change(decisions)
    thresholds = threshold_curve(decisions)

    bins = []
    for version, frame in decisions.groupby("model_version"):
        overall_bins = calibration_bins(frame).assign(model_version=version, grouping="Overall")
        race_bins = calibration_bins(frame, group_col="race_ethnicity_group").assign(
            model_version=version,
            grouping="race_ethnicity_group",
        )
        gender_bins = calibration_bins(frame, group_col="gender_group").assign(
            model_version=version,
            grouping="gender_group",
        )
        age_bins = calibration_bins(frame, group_col="age_band").assign(
            model_version=version,
            grouping="age_band",
        )
        intersection_bins = calibration_bins(frame, group_col="intersection_group").assign(
            model_version=version,
            grouping="intersection_group",
        )
        bins.extend([overall_bins, race_bins, gender_bins, age_bins, intersection_bins])
    calibration_bin_frame = pd.concat(bins, ignore_index=True)
    calibration_summary_frame = calibration_summary(decisions)

    counterfactual_scored, counterfactual_summary, counterfactual_integrity = (
        run_counterfactual_tests(applicants, training_applicants=training_applicants)
    )
    monitoring_counterfactual_scored, monitoring_counterfactual_summary, monitoring_cf_integrity = (
        run_counterfactual_tests(monitoring_applicants, training_applicants=training_applicants)
    )
    validate_counterfactual_pairs(counterfactual_integrity)
    validate_counterfactual_pairs(monitoring_cf_integrity)

    workflow = workflow_summary(decisions)
    overrides_conf = override_by_confidence(decisions)
    overrides_group = override_by_group(decisions)
    disagreements = disagreement_matrix(decisions)

    monitor_checks, monitor_payload = monitoring_report(
        decisions,
        monitoring_decisions,
        counterfactual_summary,
        monitoring_counterfactual_summary,
    )
    mitigation = mitigation_comparison(
        mitigation_scores(applicants, training_applicants=training_applicants)
    )
    sql_checks = run_sql_checks(decisions)

    headline = build_headline_metrics(
        overall,
        groups,
        calibration_summary_frame,
        counterfactual_summary,
        workflow,
        monitor_checks,
        mitigation,
        gap_uncertainty,
    )
    scorecard = {
        "disclosure": config.DISCLOSURE,
        "headline": headline,
        "monitoring": monitor_payload,
        "data_partitions": {
            "training": len(training_applicants),
            "validation": len(validation_applicants),
            "audit": len(applicants),
            "monitoring": len(monitoring_applicants),
            "validation_decision_rows": len(validation_decisions),
        },
        "artifact_files": {
            "overall_metrics": "artifacts/metrics/overall_metrics.csv",
            "group_metrics": "artifacts/metrics/group_metrics.csv",
            "counterfactual_summary": "artifacts/metrics/counterfactual_summary.csv",
            "workflow_summary": "artifacts/metrics/workflow_summary.csv",
            "monitoring_checks": "artifacts/reports/monitoring_checks.csv",
        },
    }

    overall.to_csv(config.METRICS_DIR / "overall_metrics.csv", index=False)
    groups.to_csv(config.METRICS_DIR / "group_metrics.csv", index=False)
    gap_uncertainty.to_csv(config.METRICS_DIR / "tpr_gap_uncertainty.csv", index=False)
    thresholds.to_csv(config.METRICS_DIR / "threshold_curve.csv", index=False)
    calibration_bin_frame.to_csv(config.METRICS_DIR / "calibration_bins.csv", index=False)
    calibration_summary_frame.to_csv(config.METRICS_DIR / "calibration_summary.csv", index=False)
    counterfactual_scored.to_csv(config.METRICS_DIR / "counterfactual_scored.csv", index=False)
    counterfactual_summary.to_csv(config.METRICS_DIR / "counterfactual_summary.csv", index=False)
    monitoring_counterfactual_scored.to_csv(
        config.METRICS_DIR / "monitoring_counterfactual_scored.csv", index=False
    )
    monitoring_counterfactual_summary.to_csv(
        config.METRICS_DIR / "monitoring_counterfactual_summary.csv", index=False
    )
    counterfactual_integrity.to_csv(
        config.REPORTS_DIR / "counterfactual_integrity.csv", index=False
    )
    monitoring_cf_integrity.to_csv(
        config.REPORTS_DIR / "monitoring_counterfactual_integrity.csv", index=False
    )
    workflow.to_csv(config.METRICS_DIR / "workflow_summary.csv", index=False)
    overrides_conf.to_csv(config.METRICS_DIR / "override_by_confidence.csv", index=False)
    overrides_group.to_csv(config.METRICS_DIR / "override_by_group.csv", index=False)
    disagreements.to_csv(config.METRICS_DIR / "disagreement_matrix.csv", index=False)
    monitor_checks.to_csv(config.REPORTS_DIR / "monitoring_checks.csv", index=False)
    mitigation.to_csv(config.METRICS_DIR / "mitigation_comparison.csv", index=False)
    sql_checks.to_csv(config.REPORTS_DIR / "data_quality_checks.csv", index=False)
    write_json(config.METRICS_DIR / "headline_metrics.json", headline)
    write_json(config.REPORTS_DIR / "scorecard.json", scorecard)
    write_json(config.REPORTS_DIR / "monitoring_report.json", monitor_payload)
    (config.REPORTS_DIR / "headline_narrative.json").write_text(
        json.dumps(headline["generated_narrative"], indent=2, sort_keys=True)
    )

    write_documentation(headline, overall, data_dictionary, monitor_payload)
    print("Built audit artifacts and generated documentation.")


if __name__ == "__main__":
    main()
