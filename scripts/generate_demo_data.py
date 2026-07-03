"""Generate deterministic synthetic data and scored decision tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from hai_audit import config  # noqa: E402
from hai_audit.data_generation import generate_partitioned_applicants  # noqa: E402
from hai_audit.model_simulation import (  # noqa: E402
    train_model_bundle,
    score_with_model_bundle,
    score_model_versions_with_training,
)
from hai_audit.reviewer_simulation import apply_reviewer_decisions  # noqa: E402
from hai_audit.schemas import feature_manifest  # noqa: E402
from hai_audit.validation import assert_no_real_contact_fields, run_sql_checks  # noqa: E402


def data_dictionary() -> pd.DataFrame:
    """Return a compact data dictionary for docs and downloads."""
    descriptions = {
        "applicant_id": "Synthetic applicant identifier.",
        "data_partition": "Synthetic partition label: training, validation, audit, or monitoring.",
        "model_version": "Synthetic model version label.",
        "gender_group": "Audit-only synthetic gender category.",
        "race_ethnicity_group": "Audit-only synthetic race/ethnicity category.",
        "age_band": "Audit-only synthetic age-band category.",
        "intersection_group": "Synthetic gender by race/ethnicity intersection.",
        "years_relevant_experience": "Job-relevant years of experience.",
        "technical_work_sample": "Observed technical work-sample score from 0 to 100.",
        "structured_problem_solving": "Observed structured problem-solving score from 0 to 100.",
        "communication_rubric": "Observed communication rubric score from 0 to 100.",
        "domain_knowledge": "Observed domain knowledge score from 0 to 100.",
        "role_relevant_certification": "Synthetic role-relevant certification flag.",
        "career_gap_months": "Synthetic career-gap duration in months.",
        "resume_completeness": "Observed resume completeness score from 0 to 1.",
        "resume_template_style": "Synthetic identity-adjacent resume template fixture.",
        "school_tier_proxy": "Synthetic school-tier proxy fixture.",
        "name_style_fixture": "Synthetic name-style stress-test fixture.",
        "pronoun_fixture": "Synthetic pronoun stress-test fixture.",
        "career_gap_description_style": "Synthetic career-gap phrasing fixture.",
        "application_channel": "Synthetic application channel.",
        "missingness_pattern": "Synthetic missing-data pattern.",
        "latent_technical_signal": "Latent technical signal used in the synthetic criterion.",
        "latent_problem_solving_signal": "Latent problem-solving signal used in the synthetic criterion.",
        "latent_communication_signal": "Latent communication signal used in the synthetic criterion.",
        "latent_domain_signal": "Latent domain signal used in the synthetic criterion.",
        "criterion_noise": "Deterministic random noise term used in the synthetic criterion.",
        "latent_performance": "Synthetic latent performance construct.",
        "qualified_outcome": "Synthetic outcome label; not validated real performance.",
        "model_score": "Synthetic model score from 0 to 1.",
        "model_recommendation": "Thresholded synthetic model recommendation.",
        "model_confidence": "Distance from threshold scaled from 0 to 1.",
        "model_rationale_summary": "Template rationale summary for audit inspection.",
        "human_initial_decision": "Simulated human-only initial decision.",
        "human_final_decision": "Simulated human-only final decision.",
        "human_review_score": "Simulated human-review score; not calibrated as a model probability.",
        "human_review_time_seconds": "Synthetic human-only review-time proxy.",
        "assisted_pre_policy_score": "Human/model blended score before escalation and automation-policy rules.",
        "assisted_policy_decision": "AI-assisted policy decision after escalation/automation rules.",
        "assisted_post_policy_score": "Post-policy score for workflow inspection; not used as a calibrated probability.",
        "assisted_final_decision": "Simulated AI-assisted final decision.",
        "override_flag": "Assisted decision differs from human initial decision.",
        "appropriate_override_flag": "Override corrects a human-only error in synthetic labels.",
        "harmful_override_flag": "Override changes a correct human decision to an error.",
        "escalation_flag": "Synthetic escalation policy indicator.",
        "review_time_seconds": "Synthetic review-time proxy.",
    }
    return pd.DataFrame(
        [
            {"column": column, "description": description}
            for column, description in descriptions.items()
        ]
    )


def main() -> None:
    for directory in [
        config.RAW_SYNTHETIC_DIR,
        config.PROCESSED_DIR,
        config.METRICS_DIR,
        config.REPORTS_DIR,
        config.FIGURES_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    partitions = generate_partitioned_applicants()
    training_applicants = partitions["training"]
    validation_applicants = partitions["validation"]
    applicants = partitions["audit"]
    monitoring_applicants = partitions["monitoring"]
    for frame in partitions.values():
        assert_no_real_contact_fields(frame)

    model_bundle = train_model_bundle(training_applicants)
    validation_scored = score_with_model_bundle(model_bundle, validation_applicants)
    validation_decisions = apply_reviewer_decisions(validation_scored)
    scored = score_with_model_bundle(model_bundle, applicants)
    decisions = apply_reviewer_decisions(scored)
    monitoring_scored = score_model_versions_with_training(
        training_applicants, monitoring_applicants
    )
    monitoring_decisions = apply_reviewer_decisions(monitoring_scored)

    training_applicants.to_csv(config.RAW_SYNTHETIC_DIR / "training_applicants.csv", index=False)
    validation_applicants.to_csv(
        config.RAW_SYNTHETIC_DIR / "validation_applicants.csv", index=False
    )
    applicants.to_csv(config.RAW_SYNTHETIC_DIR / "audit_applicants.csv", index=False)
    applicants.to_csv(config.RAW_SYNTHETIC_DIR / "applicants.csv", index=False)
    monitoring_applicants.to_csv(
        config.RAW_SYNTHETIC_DIR / "monitoring_applicants.csv", index=False
    )
    validation_decisions.to_csv(config.PROCESSED_DIR / "validation_decisions.csv", index=False)
    decisions.to_csv(config.PROCESSED_DIR / "decisions.csv", index=False)
    monitoring_decisions.to_csv(config.PROCESSED_DIR / "monitoring_decisions.csv", index=False)
    data_dictionary().to_csv(config.REPORTS_DIR / "data_dictionary.csv", index=False)

    (config.REPORTS_DIR / "model_feature_manifest.json").write_text(
        json.dumps(feature_manifest(), indent=2, sort_keys=True)
    )
    sql_checks = run_sql_checks(decisions)
    sql_checks.to_csv(config.REPORTS_DIR / "data_quality_checks.csv", index=False)
    if (sql_checks["status"] != "pass").any():
        raise SystemExit(sql_checks.to_string(index=False))

    print(
        "Generated synthetic data: "
        f"{len(training_applicants)} training applicants, "
        f"{len(validation_applicants)} validation applicants, "
        f"{len(applicants)} held-out audit applicants, {len(decisions)} audit decision rows, "
        f"{len(monitoring_applicants)} monitoring applicants."
    )


if __name__ == "__main__":
    main()
