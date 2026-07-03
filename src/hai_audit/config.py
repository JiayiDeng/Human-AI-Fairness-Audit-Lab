"""Central configuration for the synthetic audit lab."""

from __future__ import annotations

from pathlib import Path

CANONICAL_SEED = 20260703
N_TRAINING_APPLICANTS = 6000
N_VALIDATION_APPLICANTS = 2000
N_AUDIT_APPLICANTS = 2400
N_APPLICANTS = N_AUDIT_APPLICANTS
N_MONITORING_APPLICANTS = 800
DEFAULT_THRESHOLD = 0.50
HIGH_CONFIDENCE_THRESHOLD = 0.35
MIN_GROUP_N = 50
MIN_POSITIVE_OUTCOMES = 20
BOOTSTRAP_REPLICATES = 500
TEST_BOOTSTRAP_REPLICATES = 80

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_SYNTHETIC_DIR = DATA_DIR / "raw_synthetic"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
METRICS_DIR = ARTIFACT_DIR / "metrics"
REPORTS_DIR = ARTIFACT_DIR / "reports"
FIGURES_DIR = ARTIFACT_DIR / "figures"
DOCS_DIR = ROOT / "docs"

PARTITION_SPECS = {
    "training": {
        "n": N_TRAINING_APPLICANTS,
        "seed_offset": 0,
        "prefix": "TRN",
        "synthetic_batch": "training",
        "monitoring_shift": False,
    },
    "validation": {
        "n": N_VALIDATION_APPLICANTS,
        "seed_offset": 10_000,
        "prefix": "VAL",
        "synthetic_batch": "validation",
        "monitoring_shift": False,
    },
    "audit": {
        "n": N_AUDIT_APPLICANTS,
        "seed_offset": 20_000,
        "prefix": "AUD",
        "synthetic_batch": "heldout_audit",
        "monitoring_shift": False,
    },
    "monitoring": {
        "n": N_MONITORING_APPLICANTS,
        "seed_offset": 30_000,
        "prefix": "MON",
        "synthetic_batch": "simulated_current_monitoring",
        "monitoring_shift": True,
    },
}

MODEL_V1 = "v1_baseline"
MODEL_V2 = "v2_mitigated"
MODEL_VERSIONS = [MODEL_V1, MODEL_V2]

MITIGATION_VARIANTS = [
    "v1_baseline",
    "proxy_removal",
    "missing_data_improvement",
    "score_calibration",
    "uncertainty_escalation_band",
    "v2_combined_mitigation",
]

GENDER_GROUPS = ["Woman", "Man", "Nonbinary"]
RACE_ETHNICITY_GROUPS = [
    "Asian",
    "Black",
    "Hispanic_or_Latino",
    "White",
    "Multiracial_or_Other",
]
AGE_BANDS = ["Under_30", "Age_30_44", "Age_45_plus"]

RESUME_TEMPLATE_STYLES = ["Standard", "Dense", "Design_forward", "Minimal"]
SCHOOL_TIER_PROXIES = ["Tier_1", "Tier_2", "Tier_3", "Nontraditional"]
NAME_STYLE_FIXTURES = ["Fixture_Anglo", "Fixture_Multicultural", "Fixture_Blended"]
PRONOUN_FIXTURES = ["She_Her", "He_Him", "They_Them"]
CAREER_GAP_DESCRIPTION_STYLES = [
    "No_gap",
    "Minimal_context",
    "Contextualized",
    "Fragmented",
]
APPLICATION_CHANNELS = ["Referral", "Job_board", "Community_partner", "Campus_event"]
MISSINGNESS_PATTERNS = [
    "Complete",
    "Sparse_resume",
    "Missing_work_sample",
    "Missing_certification",
]

PROTECTED_ATTRIBUTES = ["gender_group", "race_ethnicity_group", "age_band"]
INTERSECTION_ATTRIBUTE = "intersection_group"

JOB_RELEVANT_FEATURES = [
    "years_relevant_experience",
    "technical_work_sample",
    "structured_problem_solving",
    "communication_rubric",
    "domain_knowledge",
    "role_relevant_certification",
    "career_gap_months",
    "resume_completeness",
]

V2_MODEL_JOB_FEATURES = [
    "years_relevant_experience",
    "technical_work_sample",
    "structured_problem_solving",
    "communication_rubric",
    "domain_knowledge",
    "role_relevant_certification",
]

CRITERION_INPUT_FIELDS = [
    "latent_technical_signal",
    "latent_problem_solving_signal",
    "latent_communication_signal",
    "latent_domain_signal",
    "years_relevant_experience",
    "role_relevant_certification",
    "criterion_noise",
]

AUDIT_ONLY_FEATURES = [
    "gender_group",
    "race_ethnicity_group",
    "age_band",
    "intersection_group",
]

PROXY_FEATURES = [
    "resume_template_style",
    "school_tier_proxy",
    "name_style_fixture",
    "pronoun_fixture",
    "career_gap_description_style",
    "application_channel",
    "missingness_pattern",
]

MODEL_FEATURES_V1 = JOB_RELEVANT_FEATURES + PROXY_FEATURES
MODEL_FEATURES_V2 = V2_MODEL_JOB_FEATURES

PROBLEMATIC_CONTEXT_FEATURES = ["career_gap_months", "resume_completeness"]
V2_FORBIDDEN_FEATURES = AUDIT_ONLY_FEATURES + PROXY_FEATURES + PROBLEMATIC_CONTEXT_FEATURES

REQUIRED_DECISION_COLUMNS = [
    "applicant_id",
    "data_partition",
    "model_version",
    "gender_group",
    "race_ethnicity_group",
    "age_band",
    "intersection_group",
    "years_relevant_experience",
    "technical_work_sample",
    "structured_problem_solving",
    "communication_rubric",
    "domain_knowledge",
    "role_relevant_certification",
    "career_gap_months",
    "resume_completeness",
    "resume_template_style",
    "school_tier_proxy",
    "name_style_fixture",
    "pronoun_fixture",
    "career_gap_description_style",
    "application_channel",
    "missingness_pattern",
    "latent_performance",
    "qualified_outcome",
    "model_score",
    "model_recommendation",
    "model_confidence",
    "model_rationale_summary",
    "human_initial_decision",
    "human_final_decision",
    "human_review_score",
    "human_review_time_seconds",
    "assisted_pre_policy_score",
    "assisted_policy_decision",
    "assisted_post_policy_score",
    "assisted_final_decision",
    "override_flag",
    "appropriate_override_flag",
    "harmful_override_flag",
    "escalation_flag",
    "review_time_seconds",
]

MONITORING_THRESHOLDS = {
    "accuracy_degradation": 0.03,
    "tpr_gap_increase": 0.05,
    "brier_degradation": 0.02,
    "counterfactual_flip_rate_increase": 0.02,
    "missingness_increase": 0.06,
    "population_share_shift": 0.08,
    "outcome_prevalence_shift": 0.06,
    "selection_rate_shift": 0.06,
    "override_rate_shift": 0.04,
    "escalation_rate_shift": 0.08,
    "feature_mean_shift_sd": 0.25,
    "min_group_n": MIN_GROUP_N,
}

THRESHOLD_GRID = [round(x / 100, 2) for x in range(20, 81, 5)]

DISCLOSURE = (
    "This demonstration uses synthetic applicants and simulated model/reviewer decisions. "
    "It is an evaluation and research tool, not a hiring recommendation system. "
    "Statistical disparities are diagnostic signals and do not by themselves establish "
    "causation, discrimination, or legal compliance."
)
