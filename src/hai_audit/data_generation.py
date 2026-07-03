"""Deterministic synthetic applicant generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit import config


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _clip_score(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0, 100).round(1)


def _choice_by_group(
    rng: np.random.Generator,
    groups: np.ndarray,
    probability_map: dict[str, list[float]],
    categories: list[str],
) -> np.ndarray:
    values: list[str] = []
    fallback = [1 / len(categories)] * len(categories)
    for group in groups:
        values.append(rng.choice(categories, p=probability_map.get(str(group), fallback)))
    return np.array(values, dtype=object)


def _pronouns_from_gender(gender: np.ndarray) -> np.ndarray:
    mapping = {"Woman": "She_Her", "Man": "He_Him", "Nonbinary": "They_Them"}
    return np.array([mapping[str(value)] for value in gender], dtype=object)


def generate_applicants(
    n: int = config.N_APPLICANTS,
    seed: int = config.CANONICAL_SEED,
    *,
    monitoring: bool = False,
    partition: str = "audit",
) -> pd.DataFrame:
    """Generate synthetic applicants with protected attributes available only for audit.

    Protected attributes do not enter the latent performance formula. Proxy and
    missingness fixtures are intentionally correlated with audit groups to create
    auditable workflow failure modes in model v1.
    """
    if monitoring and partition == "audit":
        partition = "monitoring"
    if partition not in config.PARTITION_SPECS:
        raise ValueError(f"Unknown data partition: {partition}")
    partition_spec = config.PARTITION_SPECS[partition]
    monitoring_shift = bool(monitoring or partition_spec["monitoring_shift"])
    rng = np.random.default_rng(seed + int(partition_spec["seed_offset"]))

    gender = rng.choice(config.GENDER_GROUPS, size=n, p=[0.46, 0.46, 0.08])
    race = rng.choice(
        config.RACE_ETHNICITY_GROUPS,
        size=n,
        p=[0.18, 0.16, 0.17, 0.42, 0.07],
    )
    age = rng.choice(config.AGE_BANDS, size=n, p=[0.34, 0.44, 0.22])

    applicant_prefix = str(partition_spec["prefix"])
    applicant_id = [f"{applicant_prefix}-{idx:06d}" for idx in range(1, n + 1)]

    latent_skill = rng.normal(0.0, 1.0, size=n)
    conscientious_signal = rng.normal(0.0, 1.0, size=n)
    role_interest = rng.normal(0.0, 1.0, size=n)

    age_experience_shift = np.select(
        [age == "Under_30", age == "Age_30_44", age == "Age_45_plus"],
        [-1.0, 1.0, 2.0],
        default=0.0,
    )
    years_experience = np.clip(
        4.8 + 2.4 * latent_skill + age_experience_shift + rng.normal(0, 1.4, size=n),
        0,
        18,
    ).round(1)

    true_technical = 63 + 13 * latent_skill + 4 * role_interest + rng.normal(0, 8, size=n)
    true_problem = 61 + 12 * latent_skill + 5 * conscientious_signal + rng.normal(0, 8, size=n)
    true_communication = 64 + 9 * latent_skill + 5 * conscientious_signal + rng.normal(0, 9, size=n)
    true_domain = 59 + 11 * latent_skill + 3 * years_experience + rng.normal(0, 8, size=n)

    channel_probs = {
        "Asian": [0.24, 0.43, 0.18, 0.15],
        "Black": [0.16, 0.45, 0.30, 0.09],
        "Hispanic_or_Latino": [0.17, 0.44, 0.28, 0.11],
        "White": [0.32, 0.42, 0.13, 0.13],
        "Multiracial_or_Other": [0.20, 0.43, 0.25, 0.12],
    }
    if monitoring_shift:
        channel_probs = {
            group: [max(0.08, probs[0] - 0.06), probs[1], min(0.38, probs[2] + 0.08), probs[3]]
            for group, probs in channel_probs.items()
        }
        channel_probs = {
            group: (np.array(probs) / np.sum(probs)).tolist()
            for group, probs in channel_probs.items()
        }
    application_channel = _choice_by_group(rng, race, channel_probs, config.APPLICATION_CHANNELS)

    school_probs = {
        "Referral": [0.28, 0.38, 0.24, 0.10],
        "Job_board": [0.16, 0.39, 0.31, 0.14],
        "Community_partner": [0.09, 0.30, 0.36, 0.25],
        "Campus_event": [0.24, 0.42, 0.24, 0.10],
    }
    school_tier = _choice_by_group(
        rng, application_channel, school_probs, config.SCHOOL_TIER_PROXIES
    )

    template_probs = {
        "Referral": [0.56, 0.20, 0.16, 0.08],
        "Job_board": [0.45, 0.29, 0.15, 0.11],
        "Community_partner": [0.32, 0.30, 0.12, 0.26],
        "Campus_event": [0.50, 0.23, 0.19, 0.08],
    }
    resume_template = _choice_by_group(
        rng, application_channel, template_probs, config.RESUME_TEMPLATE_STYLES
    )

    name_probs = {
        "Asian": [0.28, 0.54, 0.18],
        "Black": [0.30, 0.48, 0.22],
        "Hispanic_or_Latino": [0.24, 0.56, 0.20],
        "White": [0.62, 0.20, 0.18],
        "Multiracial_or_Other": [0.32, 0.39, 0.29],
    }
    name_style = _choice_by_group(rng, race, name_probs, config.NAME_STYLE_FIXTURES)
    pronouns = _pronouns_from_gender(gender)

    career_gap_base = rng.gamma(shape=1.5, scale=3.0, size=n)
    age_gap_shift = np.select(
        [age == "Under_30", age == "Age_30_44", age == "Age_45_plus"],
        [-1.0, 1.0, 2.5],
        default=0.0,
    )
    gender_gap_shift = np.select(
        [gender == "Woman", gender == "Nonbinary"],
        [1.1, 1.6],
        default=0.0,
    )
    career_gap_months = np.clip(
        career_gap_base + age_gap_shift + gender_gap_shift + rng.normal(0, 1.2, size=n),
        0,
        36,
    ).round(1)

    gap_style = np.full(n, "No_gap", dtype=object)
    has_gap = career_gap_months >= 4
    gap_style[has_gap] = rng.choice(
        ["Minimal_context", "Contextualized", "Fragmented"],
        size=int(has_gap.sum()),
        p=[0.36, 0.41, 0.23],
    )
    fragmented_mask = (gender == "Nonbinary") & has_gap & (rng.random(n) < 0.16)
    gap_style[fragmented_mask] = "Fragmented"

    missingness_probs = {
        "Standard": [0.78, 0.10, 0.06, 0.06],
        "Dense": [0.69, 0.16, 0.08, 0.07],
        "Design_forward": [0.72, 0.12, 0.08, 0.08],
        "Minimal": [0.54, 0.25, 0.13, 0.08],
    }
    if monitoring_shift:
        missingness_probs = {
            style: [max(0.40, probs[0] - 0.10), probs[1] + 0.04, probs[2] + 0.04, probs[3] + 0.02]
            for style, probs in missingness_probs.items()
        }
        missingness_probs = {
            style: (np.array(probs) / np.sum(probs)).tolist()
            for style, probs in missingness_probs.items()
        }
    missingness = _choice_by_group(
        rng, resume_template, missingness_probs, config.MISSINGNESS_PATTERNS
    )

    role_relevant_certification = rng.random(n) < _sigmoid(
        -0.25 + 0.42 * latent_skill + 0.08 * years_experience
    )

    missing_penalty = np.select(
        [
            missingness == "Sparse_resume",
            missingness == "Missing_work_sample",
            missingness == "Missing_certification",
        ],
        [5.0, 8.0, 2.5],
        default=0.0,
    )
    completeness = np.select(
        [
            missingness == "Complete",
            missingness == "Sparse_resume",
            missingness == "Missing_work_sample",
            missingness == "Missing_certification",
        ],
        [0.94, 0.73, 0.67, 0.79],
        default=0.85,
    )
    resume_completeness = np.clip(completeness + rng.normal(0, 0.05, size=n), 0.45, 1.0)
    if monitoring_shift:
        resume_completeness = np.clip(resume_completeness - 0.03, 0.40, 1.0)

    technical = _clip_score(
        true_technical - (missingness == "Missing_work_sample") * missing_penalty
    )
    problem = _clip_score(true_problem - (missingness == "Sparse_resume") * 0.35 * missing_penalty)
    communication = _clip_score(
        true_communication
        - (resume_template == "Minimal") * 2.2
        - (gap_style == "Fragmented") * 1.8
    )
    domain = _clip_score(true_domain - (missingness == "Sparse_resume") * 1.6)

    criterion_noise = rng.normal(0, 0.32, size=n)
    latent_performance = (
        0.30 * (true_technical - 60) / 15
        + 0.24 * (true_problem - 60) / 15
        + 0.18 * (true_communication - 60) / 15
        + 0.16 * (true_domain - 60) / 15
        + 0.08 * (years_experience - 5) / 4
        + 0.08 * role_relevant_certification.astype(float)
        + criterion_noise
    )
    qualified_probability = _sigmoid(1.25 * (latent_performance - 0.08))
    qualified_outcome = rng.binomial(1, qualified_probability).astype(int)

    df = pd.DataFrame(
        {
            "applicant_id": applicant_id,
            "data_partition": partition,
            "gender_group": gender,
            "race_ethnicity_group": race,
            "age_band": age,
            "intersection_group": [f"{g} x {r}" for g, r in zip(gender, race, strict=True)],
            "years_relevant_experience": years_experience,
            "technical_work_sample": technical,
            "structured_problem_solving": problem,
            "communication_rubric": communication,
            "domain_knowledge": domain,
            "role_relevant_certification": role_relevant_certification.astype(int),
            "career_gap_months": career_gap_months,
            "resume_completeness": resume_completeness.round(3),
            "resume_template_style": resume_template,
            "school_tier_proxy": school_tier,
            "name_style_fixture": name_style,
            "pronoun_fixture": pronouns,
            "career_gap_description_style": gap_style,
            "application_channel": application_channel,
            "missingness_pattern": missingness,
            "latent_technical_signal": true_technical.round(4),
            "latent_problem_solving_signal": true_problem.round(4),
            "latent_communication_signal": true_communication.round(4),
            "latent_domain_signal": true_domain.round(4),
            "criterion_noise": criterion_noise.round(4),
            "latent_performance": latent_performance.round(4),
            "qualified_outcome": qualified_outcome,
            "synthetic_batch": str(partition_spec["synthetic_batch"]),
        }
    )
    return df


def generate_partitioned_applicants(
    seed: int = config.CANONICAL_SEED,
) -> dict[str, pd.DataFrame]:
    """Generate all canonical synthetic partitions with non-overlapping IDs."""
    partitions: dict[str, pd.DataFrame] = {}
    for partition, spec in config.PARTITION_SPECS.items():
        partitions[partition] = generate_applicants(
            n=int(spec["n"]),
            seed=seed,
            partition=partition,
        )
    return partitions
