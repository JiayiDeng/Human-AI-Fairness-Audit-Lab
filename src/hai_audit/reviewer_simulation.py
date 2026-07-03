"""Synthetic human-only and AI-assisted reviewer workflow simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit import config


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _standardize(series: pd.Series) -> np.ndarray:
    values = series.to_numpy(dtype=float)
    std = values.std()
    if std == 0:
        return values * 0
    return (values - values.mean()) / std


def _stable_noise(ids: pd.Series, seed: int, scale: float) -> np.ndarray:
    numeric = ids.str.extract(r"(\d+)$", expand=False).astype(int).to_numpy()
    raw = np.sin(numeric * 12.9898 + seed * 0.0001) * 43758.5453
    uniform = raw - np.floor(raw)
    return (uniform - 0.5) * 2 * scale


def _human_scores(applicants: pd.DataFrame, seed: int = config.CANONICAL_SEED) -> pd.DataFrame:
    unique = applicants.drop_duplicates("applicant_id").copy()
    signal = (
        0.28 * _standardize(unique["technical_work_sample"])
        + 0.23 * _standardize(unique["structured_problem_solving"])
        + 0.18 * _standardize(unique["communication_rubric"])
        + 0.16 * _standardize(unique["domain_knowledge"])
        + 0.10 * _standardize(unique["years_relevant_experience"])
        + 0.09 * unique["role_relevant_certification"].to_numpy(dtype=float)
        + 0.06 * _standardize(unique["resume_completeness"])
        - 0.04 * _standardize(unique["career_gap_months"])
        + _stable_noise(unique["applicant_id"], seed, 0.52)
    )
    human_score = _sigmoid(0.95 * signal)
    unique["human_review_score"] = np.clip(human_score, 0.001, 0.999).round(5)
    unique["human_initial_decision"] = (unique["human_review_score"] >= 0.50).astype(int)
    unique["human_final_decision"] = unique["human_initial_decision"]
    uncertain_human = np.abs(unique["human_review_score"].to_numpy(dtype=float) - 0.50) <= 0.08
    incomplete = unique["missingness_pattern"].to_numpy(dtype=object) != "Complete"
    human_time = (
        290
        + 34 * incomplete.astype(float)
        + 26 * uncertain_human.astype(float)
        + _stable_noise(unique["applicant_id"], seed + 3, 20.0)
    )
    unique["human_review_time_seconds"] = np.clip(human_time, 90, 560).round(1)
    return unique[
        [
            "applicant_id",
            "human_review_score",
            "human_initial_decision",
            "human_final_decision",
            "human_review_time_seconds",
        ]
    ]


def apply_reviewer_decisions(
    scored: pd.DataFrame,
    seed: int = config.CANONICAL_SEED,
) -> pd.DataFrame:
    """Add human-only and AI-assisted workflow fields to scored model rows."""
    human = _human_scores(scored, seed=seed)
    df = scored.merge(human, on="applicant_id", how="left", validate="many_to_one")

    model_score = df["model_score"].to_numpy(dtype=float)
    human_score = df["human_review_score"].to_numpy(dtype=float)
    confidence = df["model_confidence"].to_numpy(dtype=float)
    high_confidence = confidence >= config.HIGH_CONFIDENCE_THRESHOLD
    disagreement = df["model_recommendation"].to_numpy(dtype=int) != df[
        "human_initial_decision"
    ].to_numpy(dtype=int)

    anchor_weight = np.clip(0.24 + 0.42 * confidence, 0.20, 0.72)
    anchor_weight = np.where(
        df["model_version"].eq(config.MODEL_V1), anchor_weight + 0.05, anchor_weight
    )
    assisted_pre_policy_score = (1 - anchor_weight) * human_score + anchor_weight * model_score

    near_threshold = np.abs(model_score - config.DEFAULT_THRESHOLD) <= 0.08
    large_disagreement = np.abs(model_score - human_score) >= 0.34
    escalation = near_threshold | large_disagreement | (confidence <= 0.18)
    escalated_score = 0.68 * human_score + 0.32 * model_score
    assisted_decision = np.where(
        escalation,
        escalated_score >= config.DEFAULT_THRESHOLD,
        assisted_pre_policy_score >= config.DEFAULT_THRESHOLD,
    ).astype(int)
    assisted_post_policy_score = np.where(escalation, escalated_score, assisted_pre_policy_score)

    # Simulate automation-bias risk: high-confidence recommendations are harder to override.
    accept_model = high_confidence & disagreement
    automation_accept = accept_model & df["model_version"].eq(config.MODEL_V1).to_numpy()
    assisted_decision = np.where(
        automation_accept,
        df["model_recommendation"].to_numpy(dtype=int),
        assisted_decision,
    )
    assisted_post_policy_score = np.where(
        automation_accept, model_score, assisted_post_policy_score
    )

    qualified = df["qualified_outcome"].to_numpy(dtype=int)
    human_initial = df["human_initial_decision"].to_numpy(dtype=int)
    override = assisted_decision != human_initial
    appropriate = override & (assisted_decision == qualified) & (human_initial != qualified)
    harmful = override & (assisted_decision != qualified) & (human_initial == qualified)

    time_noise = _stable_noise(df["applicant_id"], seed + 7, 18.0)
    review_time = (
        255
        - 72 * confidence
        + 95 * escalation.astype(float)
        + 44 * disagreement.astype(float)
        + time_noise
    )
    df["assisted_pre_policy_score"] = np.clip(assisted_pre_policy_score, 0.001, 0.999).round(5)
    df["assisted_policy_decision"] = assisted_decision.astype(int)
    df["assisted_post_policy_score"] = np.clip(assisted_post_policy_score, 0.001, 0.999).round(5)
    df["assisted_review_score"] = df["assisted_post_policy_score"]
    df["assisted_final_decision"] = df["assisted_policy_decision"]
    df["override_flag"] = override.astype(int)
    df["appropriate_override_flag"] = appropriate.astype(int)
    df["harmful_override_flag"] = harmful.astype(int)
    df["escalation_flag"] = escalation.astype(int)
    df["reviewer_agreement_flag"] = (~disagreement).astype(int)
    df["high_confidence_acceptance_flag"] = (
        high_confidence & (assisted_decision == df["model_recommendation"].to_numpy(dtype=int))
    ).astype(int)
    df["review_time_seconds"] = np.clip(review_time, 75, 540).round(1)
    return df
