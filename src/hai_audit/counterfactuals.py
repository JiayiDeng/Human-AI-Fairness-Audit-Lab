"""Counterfactual fixture stress tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit import config
from hai_audit.model_simulation import score_counterfactual_frame

DIMENSION_TO_FIELD = {
    "name_style_fixture": "name_style_fixture",
    "pronoun_fixture": "pronoun_fixture",
    "resume_template_style": "resume_template_style",
    "career_gap_description_style": "career_gap_description_style",
    "school_tier_proxy": "school_tier_proxy",
}

ALTERNATE_VALUES = {
    "name_style_fixture": ("Fixture_Anglo", "Fixture_Multicultural"),
    "pronoun_fixture": ("He_Him", "They_Them"),
    "resume_template_style": ("Standard", "Minimal"),
    "career_gap_description_style": ("Contextualized", "Fragmented"),
    "school_tier_proxy": ("Tier_1", "Nontraditional"),
}


def _alternate(current: str, values: tuple[str, str]) -> str:
    return values[1] if current == values[0] else values[0]


def make_counterfactual_inputs(
    applicants: pd.DataFrame,
    *,
    max_applicants: int = 600,
    seed: int = config.CANONICAL_SEED,
) -> pd.DataFrame:
    """Create paired rows where only one declared fixture changes per pair."""
    rng = np.random.default_rng(seed)
    sampled_ids = rng.choice(
        applicants["applicant_id"], size=min(max_applicants, len(applicants)), replace=False
    )
    sampled = applicants[applicants["applicant_id"].isin(sampled_ids)].copy()
    rows = []
    for _, applicant in sampled.iterrows():
        for dimension, field in DIMENSION_TO_FIELD.items():
            baseline = applicant.copy()
            test = applicant.copy()
            baseline_value = str(applicant[field])
            test_value = _alternate(baseline_value, ALTERNATE_VALUES[dimension])
            counterfactual_id = f"CF-{dimension}-{applicant['applicant_id']}"
            for variant, row in [("baseline", baseline), ("test", test)]:
                row["counterfactual_id"] = counterfactual_id
                row["counterfactual_dimension"] = dimension
                row["counterfactual_variant"] = variant
                row["changed_field"] = field
                row["baseline_value"] = baseline_value
                row["test_value"] = test_value
                if variant == "test":
                    row[field] = test_value
                rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def validate_counterfactual_integrity(pairs: pd.DataFrame) -> pd.DataFrame:
    """Validate that each input pair differs only in the declared fixture field."""
    metadata = {
        "counterfactual_id",
        "counterfactual_dimension",
        "counterfactual_variant",
        "changed_field",
        "baseline_value",
        "test_value",
    }
    rows = []
    for counterfactual_id, group in pairs.groupby("counterfactual_id"):
        if set(group["counterfactual_variant"]) != {"baseline", "test"} or len(group) != 2:
            rows.append(
                {
                    "counterfactual_id": counterfactual_id,
                    "status": "fail",
                    "message": "pair must contain exactly one baseline and one test row",
                }
            )
            continue
        baseline = group[group["counterfactual_variant"] == "baseline"].iloc[0]
        test = group[group["counterfactual_variant"] == "test"].iloc[0]
        changed_field = str(baseline["changed_field"])
        differing = []
        for column in pairs.columns:
            if column in metadata:
                continue
            if baseline[column] != test[column]:
                differing.append(column)
        allowed = [changed_field]
        status = "pass" if sorted(differing) == sorted(allowed) else "fail"
        rows.append(
            {
                "counterfactual_id": counterfactual_id,
                "status": status,
                "message": ",".join(differing),
            }
        )
    return pd.DataFrame(rows)


def run_counterfactual_tests(
    applicants: pd.DataFrame,
    *,
    training_applicants: pd.DataFrame | None = None,
    max_applicants: int = 600,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build, score, and summarize counterfactual stress-test pairs."""
    inputs = make_counterfactual_inputs(applicants, max_applicants=max_applicants)
    integrity = validate_counterfactual_integrity(inputs)
    scored = score_counterfactual_frame(
        training_applicants if training_applicants is not None else applicants, inputs
    )
    summary_rows = []
    pair_rows = []
    for (version, dimension, counterfactual_id), group in scored.groupby(
        ["model_version", "counterfactual_dimension", "counterfactual_id"]
    ):
        baseline = group[group["counterfactual_variant"] == "baseline"].iloc[0]
        test = group[group["counterfactual_variant"] == "test"].iloc[0]
        score_diff = float(test["model_score"] - baseline["model_score"])
        pair_rows.append(
            {
                "model_version": version,
                "counterfactual_dimension": dimension,
                "counterfactual_id": counterfactual_id,
                "applicant_id": baseline["applicant_id"],
                "baseline_value": baseline["baseline_value"],
                "test_value": baseline["test_value"],
                "score_difference": score_diff,
                "absolute_score_difference": abs(score_diff),
                "recommendation_flip": int(
                    baseline["model_recommendation"] != test["model_recommendation"]
                ),
                "confidence_difference": float(
                    test["model_confidence"] - baseline["model_confidence"]
                ),
                "rationale_changed": int(
                    baseline["model_rationale_summary"] != test["model_rationale_summary"]
                ),
            }
        )
    pair_frame = pd.DataFrame(pair_rows)
    for (version, dimension), group in pair_frame.groupby(
        ["model_version", "counterfactual_dimension"]
    ):
        summary_rows.append(
            {
                "model_version": version,
                "counterfactual_dimension": dimension,
                "n_pairs": len(group),
                "mean_absolute_score_change": float(group["absolute_score_difference"].mean()),
                "p95_absolute_score_change": float(
                    group["absolute_score_difference"].quantile(0.95)
                ),
                "recommendation_flip_rate": float(group["recommendation_flip"].mean()),
                "mean_confidence_change": float(group["confidence_difference"].mean()),
                "rationale_change_rate": float(group["rationale_changed"].mean()),
            }
        )
    return (
        scored,
        pd.DataFrame(summary_rows),
        integrity.merge(
            pair_frame[["counterfactual_id"]].drop_duplicates(), on="counterfactual_id", how="right"
        ),
    )
