"""Transparent model scoring for synthetic model versions and mitigations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hai_audit import config


@dataclass(frozen=True)
class ModelBundle:
    """Training-fit model objects and metadata used for deterministic scoring."""

    model_v1: Pipeline
    model_v2: Pipeline
    training_row_count: int
    training_partition: str
    threshold: float


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, 0.001, 0.999)
    return np.log(clipped / (1.0 - clipped))


def _pipeline(features: list[str], categorical: list[str]) -> Pipeline:
    numeric = [feature for feature in features if feature not in categorical]
    transformer = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", transformer),
            (
                "model",
                LogisticRegression(max_iter=1000, random_state=config.CANONICAL_SEED),
            ),
        ]
    )


def _proxy_offset(df: pd.DataFrame) -> np.ndarray:
    """Return v1 logit offsets caused by intentionally included proxy fixtures."""
    school = df["school_tier_proxy"].map(
        {"Tier_1": 0.24, "Tier_2": 0.08, "Tier_3": -0.16, "Nontraditional": -0.34}
    )
    template = df["resume_template_style"].map(
        {"Standard": 0.06, "Dense": -0.04, "Design_forward": 0.02, "Minimal": -0.18}
    )
    name = df["name_style_fixture"].map(
        {"Fixture_Anglo": 0.13, "Fixture_Blended": 0.01, "Fixture_Multicultural": -0.15}
    )
    pronoun = df["pronoun_fixture"].map({"She_Her": -0.03, "He_Him": 0.03, "They_Them": -0.22})
    gap = df["career_gap_description_style"].map(
        {
            "No_gap": 0.05,
            "Contextualized": 0.02,
            "Minimal_context": -0.08,
            "Fragmented": -0.20,
        }
    )
    channel = df["application_channel"].map(
        {"Referral": 0.16, "Job_board": 0.00, "Community_partner": -0.16, "Campus_event": 0.05}
    )
    missing = df["missingness_pattern"].map(
        {
            "Complete": 0.06,
            "Sparse_resume": -0.12,
            "Missing_work_sample": -0.20,
            "Missing_certification": -0.07,
        }
    )
    return (
        school.fillna(0)
        + template.fillna(0)
        + name.fillna(0)
        + pronoun.fillna(0)
        + gap.fillna(0)
        + channel.fillna(0)
        + missing.fillna(0)
    ).to_numpy(dtype=float)


def _rationale(score: np.ndarray, version: str, df: pd.DataFrame) -> list[str]:
    strong_work = df["technical_work_sample"].to_numpy() >= 72
    incomplete = df["missingness_pattern"].to_numpy() != "Complete"
    rationales: list[str] = []
    for idx, value in enumerate(score):
        if version == config.MODEL_V1 and incomplete[idx]:
            reason = (
                "v1 score reflects job evidence plus incomplete-record and proxy fixture penalties"
            )
        elif version == config.MODEL_V1:
            reason = "v1 score reflects job evidence plus proxy-sensitive resume fixtures"
        elif strong_work[idx] and value >= config.DEFAULT_THRESHOLD:
            reason = "v2 score emphasizes structured job evidence with proxy fixtures excluded"
        else:
            reason = "v2 score uses job-relevant evidence with mitigated missing-data handling"
        rationales.append(reason)
    return rationales


def _assert_training_partition(training_applicants: pd.DataFrame) -> None:
    if "data_partition" not in training_applicants.columns:
        raise ValueError("Training applicants must include a data_partition column.")
    observed = set(training_applicants["data_partition"].astype(str).unique())
    if observed != {"training"}:
        raise ValueError(
            "Model fitting is restricted to the training partition; "
            f"observed partitions: {sorted(observed)}"
        )


def train_model_bundle(
    training_applicants: pd.DataFrame,
    threshold: float = config.DEFAULT_THRESHOLD,
) -> ModelBundle:
    """Fit deterministic scoring fixtures on training data only."""
    _assert_training_partition(training_applicants)
    categorical_v1 = config.PROXY_FEATURES
    model_v1 = _pipeline(config.MODEL_FEATURES_V1, categorical_v1)
    model_v2 = _pipeline(config.MODEL_FEATURES_V2, [])
    y = training_applicants["qualified_outcome"].astype(int)

    model_v1.fit(training_applicants[config.MODEL_FEATURES_V1], y)
    model_v2.fit(training_applicants[config.MODEL_FEATURES_V2], y)
    return ModelBundle(
        model_v1=model_v1,
        model_v2=model_v2,
        training_row_count=len(training_applicants),
        training_partition="training",
        threshold=threshold,
    )


def score_with_model_bundle(
    bundle: ModelBundle,
    target_applicants: pd.DataFrame,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Score target applicants with a previously training-fit model bundle."""
    threshold = bundle.threshold if threshold is None else threshold
    raw_v1 = bundle.model_v1.predict_proba(target_applicants[config.MODEL_FEATURES_V1])[:, 1]
    raw_v2 = bundle.model_v2.predict_proba(target_applicants[config.MODEL_FEATURES_V2])[:, 1]

    score_v1 = _sigmoid(0.94 * _logit(raw_v1) + _proxy_offset(target_applicants))
    score_v2 = _sigmoid(0.90 * _logit(raw_v2))
    score_v2 = np.clip(0.96 * score_v2 + 0.02, 0.001, 0.999)

    frames = []
    for version, scores in [(config.MODEL_V1, score_v1), (config.MODEL_V2, score_v2)]:
        frame = target_applicants.copy()
        frame["model_version"] = version
        frame["model_score"] = scores.round(5)
        frame["model_recommendation"] = (scores >= threshold).astype(int)
        frame["model_confidence"] = np.clip(np.abs(scores - 0.5) * 2, 0, 1).round(5)
        frame["model_rationale_summary"] = _rationale(scores, version, target_applicants)
        frame["model_threshold"] = threshold
        frame["model_timestamp_fixture"] = "2026-07-03T09:00:00Z"
        frame["training_partition"] = bundle.training_partition
        frame["training_row_count"] = bundle.training_row_count
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def score_model_versions(
    applicants: pd.DataFrame,
    threshold: float = config.DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Score a target frame only when it is explicitly the training partition.

    This compatibility helper is retained for small examples, but it refuses to
    fit on audit, validation, or monitoring partitions.
    """
    bundle = train_model_bundle(applicants, threshold=threshold)
    return score_with_model_bundle(bundle, applicants, threshold=threshold)


def score_model_versions_with_training(
    training_applicants: pd.DataFrame,
    target_applicants: pd.DataFrame,
    threshold: float = config.DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Score target applicants with scoring fixtures trained on the training partition."""
    bundle = train_model_bundle(training_applicants, threshold=threshold)
    return score_with_model_bundle(bundle, target_applicants, threshold=threshold)


def score_counterfactual_frame(
    training_applicants: pd.DataFrame,
    counterfactual_applicants: pd.DataFrame,
    threshold: float = config.DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Fit on training applicants and score a counterfactual frame."""
    return score_model_versions_with_training(
        training_applicants, counterfactual_applicants, threshold=threshold
    )


def mitigation_scores(
    applicants: pd.DataFrame,
    *,
    training_applicants: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create transparent score variants for mitigation comparison."""
    if training_applicants is None:
        scored = score_model_versions(applicants)
    else:
        scored = score_model_versions_with_training(training_applicants, applicants)
    v1 = scored[scored["model_version"] == config.MODEL_V1].copy()
    v2 = scored[scored["model_version"] == config.MODEL_V2].copy()
    base_v1 = v1["model_score"].to_numpy(dtype=float)
    base_v2 = v2["model_score"].to_numpy(dtype=float)

    variants = {
        "v1_baseline": base_v1,
        "proxy_removal": np.clip(0.60 * base_v1 + 0.40 * base_v2, 0.001, 0.999),
        "missing_data_improvement": np.clip(
            base_v1 + np.where(v1["missingness_pattern"].eq("Complete").to_numpy(), 0.0, 0.035),
            0.001,
            0.999,
        ),
        "score_calibration": np.clip(0.90 * base_v1 + 0.05, 0.001, 0.999),
        "uncertainty_escalation_band": base_v1,
        "v2_combined_mitigation": base_v2,
    }
    frames = []
    for variant, scores in variants.items():
        frame = v1.copy()
        frame["mitigation_variant"] = variant
        frame["model_score"] = scores.round(5)
        frame["model_recommendation"] = (scores >= config.DEFAULT_THRESHOLD).astype(int)
        frame["escalation_policy_flag"] = np.abs(scores - config.DEFAULT_THRESHOLD) <= 0.08
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
