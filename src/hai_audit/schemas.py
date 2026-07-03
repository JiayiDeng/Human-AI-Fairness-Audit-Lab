"""Schema definitions and category validation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from hai_audit import config


@dataclass(frozen=True)
class CategorySpec:
    column: str
    allowed_values: list[str]


CATEGORY_SPECS = [
    CategorySpec("gender_group", config.GENDER_GROUPS),
    CategorySpec("race_ethnicity_group", config.RACE_ETHNICITY_GROUPS),
    CategorySpec("age_band", config.AGE_BANDS),
    CategorySpec("resume_template_style", config.RESUME_TEMPLATE_STYLES),
    CategorySpec("school_tier_proxy", config.SCHOOL_TIER_PROXIES),
    CategorySpec("name_style_fixture", config.NAME_STYLE_FIXTURES),
    CategorySpec("pronoun_fixture", config.PRONOUN_FIXTURES),
    CategorySpec("career_gap_description_style", config.CAREER_GAP_DESCRIPTION_STYLES),
    CategorySpec("application_channel", config.APPLICATION_CHANNELS),
    CategorySpec("missingness_pattern", config.MISSINGNESS_PATTERNS),
    CategorySpec("model_version", config.MODEL_VERSIONS),
]


def missing_columns(df: pd.DataFrame, required_columns: list[str]) -> list[str]:
    """Return required columns absent from a frame."""
    return [column for column in required_columns if column not in df.columns]


def category_violations(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return invalid categorical values by column."""
    violations: dict[str, list[str]] = {}
    for spec in CATEGORY_SPECS:
        if spec.column not in df.columns:
            continue
        observed = set(df[spec.column].dropna().astype(str).unique())
        invalid = sorted(observed.difference(spec.allowed_values))
        if invalid:
            violations[spec.column] = invalid
    return violations


def ensure_required_schema(df: pd.DataFrame, required_columns: list[str] | None = None) -> None:
    """Raise a ValueError when required columns or categories are invalid."""
    required = required_columns or config.REQUIRED_DECISION_COLUMNS
    missing = missing_columns(df, required)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    violations = category_violations(df)
    if violations:
        raise ValueError(f"Invalid category values: {violations}")


def feature_manifest() -> dict[str, list[str]]:
    """Return the model feature manifest used by scripts, docs, and tests."""
    return {
        "job_relevant_features": config.JOB_RELEVANT_FEATURES,
        "audit_only_features": config.AUDIT_ONLY_FEATURES,
        "proxy_features": config.PROXY_FEATURES,
        "model_v1_features": config.MODEL_FEATURES_V1,
        "model_v2_features": config.MODEL_FEATURES_V2,
        "criterion_input_fields": config.CRITERION_INPUT_FIELDS,
        "v2_forbidden_features": config.V2_FORBIDDEN_FEATURES,
        "excluded_from_models": config.AUDIT_ONLY_FEATURES,
    }
