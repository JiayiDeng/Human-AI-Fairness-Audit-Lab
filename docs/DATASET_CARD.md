# Dataset Card

## Synthetic Origin

The dataset is generated entirely inside this repository with seed `20260703`. It contains 6000 training applicants, 2000 validation applicants, 2400 held-out audit applicants, and 800 shifted monitoring applicants for a fictional analytical role.

## Schema

- `applicant_id`: Synthetic applicant identifier.
- `data_partition`: Synthetic partition label: training, validation, audit, or monitoring.
- `model_version`: Synthetic model version label.
- `gender_group`: Audit-only synthetic gender category.
- `race_ethnicity_group`: Audit-only synthetic race/ethnicity category.
- `age_band`: Audit-only synthetic age-band category.
- `intersection_group`: Synthetic gender by race/ethnicity intersection.
- `years_relevant_experience`: Job-relevant years of experience.
- `technical_work_sample`: Observed technical work-sample score from 0 to 100.
- `structured_problem_solving`: Observed structured problem-solving score from 0 to 100.
- `communication_rubric`: Observed communication rubric score from 0 to 100.
- `domain_knowledge`: Observed domain knowledge score from 0 to 100.
- `role_relevant_certification`: Synthetic role-relevant certification flag.
- `career_gap_months`: Synthetic career-gap duration in months.
- `resume_completeness`: Observed resume completeness score from 0 to 1.
- `resume_template_style`: Synthetic identity-adjacent resume template fixture.
- `school_tier_proxy`: Synthetic school-tier proxy fixture.
- `name_style_fixture`: Synthetic name-style stress-test fixture.
- `pronoun_fixture`: Synthetic pronoun stress-test fixture.
- `career_gap_description_style`: Synthetic career-gap phrasing fixture.
- `application_channel`: Synthetic application channel.
- `missingness_pattern`: Synthetic missing-data pattern.
- `latent_technical_signal`: Latent technical signal used in the synthetic criterion.
- `latent_problem_solving_signal`: Latent problem-solving signal used in the synthetic criterion.
- `latent_communication_signal`: Latent communication signal used in the synthetic criterion.
- `latent_domain_signal`: Latent domain signal used in the synthetic criterion.
- `criterion_noise`: Deterministic random noise term used in the synthetic criterion.
- `latent_performance`: Synthetic latent performance construct.
- `qualified_outcome`: Synthetic outcome label; not validated real performance.
- `model_score`: Synthetic model score from 0 to 1.
- `model_recommendation`: Thresholded synthetic model recommendation.
- `model_confidence`: Distance from threshold scaled from 0 to 1.
- `model_rationale_summary`: Template rationale summary for audit inspection.
- `human_initial_decision`: Simulated human-only initial decision.
- `human_final_decision`: Simulated human-only final decision.
- `human_review_score`: Simulated human-review score; not calibrated as a model probability.
- `human_review_time_seconds`: Synthetic human-only review-time proxy.
- `assisted_pre_policy_score`: Human/model blended score before escalation and automation-policy rules.
- `assisted_policy_decision`: AI-assisted policy decision after escalation/automation rules.
- `assisted_post_policy_score`: Post-policy score for workflow inspection; not used as a calibrated probability.
- `assisted_final_decision`: Simulated AI-assisted final decision.
- `override_flag`: Assisted decision differs from human initial decision.
- `appropriate_override_flag`: Override corrects a human-only error in synthetic labels.
- `harmful_override_flag`: Override changes a correct human decision to an error.
- `escalation_flag`: Synthetic escalation policy indicator.
- `review_time_seconds`: Synthetic review-time proxy.

## Distributions

The generator creates audit-only gender, race/ethnicity, and age-band categories; job-relevant evidence; proxy fixtures; synthetic model outputs; and simulated reviewer decisions. Categories are not exhaustive descriptions of real identity.

## Criterion Construction

The synthetic outcome is generated from latent job-performance signals, role-relevant experience/certification, and deterministic random noise. Career-gap months, resume completeness, name-style fixtures, pronoun fixtures, school-tier proxy, application channel, protected/audit attributes, and other audit-only fields are not direct inputs to the synthetic criterion. Age band can correlate with years of experience in the generator; this is documented as a construct-validity caveat, not a claim about real age effects.

## Embedded Failure Modes

Model v1 intentionally uses selected proxy fixtures and harsher missing-data penalties. V2 excludes identity-adjacent fixtures, `career_gap_months`, and `resume_completeness` from scoring.

## Protected/Audit Attributes

Protected attributes are available only for audit analysis and are excluded from model feature manifests.

## Missingness

Missingness is synthetic and varies by resume template and channel to create a measurable data-quality risk.

## Prohibited Use and Privacy

This data must not be used for real hiring, employment, legal, or compliance decisions. It contains no real applicants, contact fields, resumes, or personal data.

## Reproduction

Run `python scripts/generate_demo_data.py` followed by `python scripts/build_artifacts.py`.
