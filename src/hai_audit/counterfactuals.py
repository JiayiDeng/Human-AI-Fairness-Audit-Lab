"""Counterfactual fixture stress tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from hai_audit import config
from hai_audit.model_simulation import score_counterfactual_frame

DIRECT_INPUT_SUITE = "direct_input_invariance"
END_TO_END_SUITE = "end_to_end_extraction_sensitivity"

SUITE_LABELS = {
    DIRECT_INPUT_SUITE: "Direct-input invariance regression tests",
    END_TO_END_SUITE: "End-to-end extraction sensitivity tests",
}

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

LATENT_PAIR_COLUMNS = [
    "latent_technical_signal",
    "latent_problem_solving_signal",
    "latent_communication_signal",
    "latent_domain_signal",
    "years_relevant_experience",
    "role_relevant_certification",
    "criterion_noise",
    "latent_performance",
    "qualified_outcome",
]

OBSERVED_EXTRACTION_COLUMNS = [
    "technical_work_sample",
    "structured_problem_solving",
    "communication_rubric",
    "domain_knowledge",
    "resume_completeness",
]

EXTRACTION_ADJUSTMENTS = {
    "name_style_fixture": {
        "Fixture_Anglo": {},
        "Fixture_Multicultural": {"communication_rubric": -0.6},
    },
    "pronoun_fixture": {
        "He_Him": {},
        "They_Them": {"communication_rubric": -0.5, "resume_completeness": -0.01},
    },
    "resume_template_style": {
        "Standard": {},
        "Minimal": {
            "technical_work_sample": -1.2,
            "structured_problem_solving": -0.8,
            "communication_rubric": -2.2,
            "resume_completeness": -0.08,
        },
    },
    "career_gap_description_style": {
        "Contextualized": {},
        "Fragmented": {"communication_rubric": -1.8, "resume_completeness": -0.02},
    },
    "school_tier_proxy": {
        "Tier_1": {},
        "Nontraditional": {"domain_knowledge": -1.4, "resume_completeness": -0.015},
    },
}


def _alternate(current: str, values: tuple[str, str]) -> str:
    return values[1] if current == values[0] else values[0]


def _sample_applicants(
    applicants: pd.DataFrame,
    *,
    max_applicants: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sampled_ids = rng.choice(
        applicants["applicant_id"], size=min(max_applicants, len(applicants)), replace=False
    )
    return applicants[applicants["applicant_id"].isin(sampled_ids)].copy()


def _base_pair_metadata(
    row: pd.Series,
    *,
    suite: str,
    dimension: str,
    changed_field: str,
    baseline_value: str,
    test_value: str,
) -> dict[str, object]:
    return {
        "counterfactual_id": f"CF-{suite}-{dimension}-{row['applicant_id']}",
        "counterfactual_suite": suite,
        "counterfactual_suite_label": SUITE_LABELS[suite],
        "counterfactual_dimension": dimension,
        "changed_field": changed_field,
        "baseline_value": baseline_value,
        "test_value": test_value,
    }


def _with_metadata(
    row: pd.Series,
    metadata: dict[str, object],
    *,
    variant: str,
) -> pd.Series:
    updated = row.copy()
    for key, value in metadata.items():
        updated[key] = value
    updated["counterfactual_variant"] = variant
    return updated


def make_counterfactual_inputs(
    applicants: pd.DataFrame,
    *,
    max_applicants: int = 600,
    seed: int = config.CANONICAL_SEED,
) -> pd.DataFrame:
    """Create direct-input pairs where only one declared fixture changes per pair."""
    sampled = _sample_applicants(applicants, max_applicants=max_applicants, seed=seed)
    rows = []
    for _, applicant in sampled.iterrows():
        for dimension, field in DIMENSION_TO_FIELD.items():
            baseline_value = str(applicant[field])
            test_value = _alternate(baseline_value, ALTERNATE_VALUES[dimension])
            metadata = _base_pair_metadata(
                applicant,
                suite=DIRECT_INPUT_SUITE,
                dimension=dimension,
                changed_field=field,
                baseline_value=baseline_value,
                test_value=test_value,
            )
            baseline = _with_metadata(applicant, metadata, variant="baseline")
            test = _with_metadata(applicant, metadata, variant="test")
            baseline["observed_changed_fields"] = ""
            test["observed_changed_fields"] = ""
            test[field] = test_value
            rows.extend([baseline, test])
    return pd.DataFrame(rows).reset_index(drop=True)


def _clip_score(value: float) -> float:
    return float(np.clip(value, 0, 100).round(1))


def _apply_extraction_layer(row: pd.Series, dimension: str) -> tuple[pd.Series, list[str]]:
    fixture_value = str(row[DIMENSION_TO_FIELD[dimension]])
    adjustments = EXTRACTION_ADJUSTMENTS.get(dimension, {}).get(fixture_value, {})
    updated = row.copy()
    changed: list[str] = []
    for field, delta in adjustments.items():
        original = float(updated[field])
        if field == "resume_completeness":
            new_value = float(np.clip(original + delta, 0.40, 1.0).round(3))
        else:
            new_value = _clip_score(original + delta)
        if new_value != original:
            updated[field] = new_value
            changed.append(field)
    return updated, changed


def make_end_to_end_counterfactual_inputs(
    applicants: pd.DataFrame,
    *,
    max_applicants: int = 600,
    seed: int = config.CANONICAL_SEED,
) -> pd.DataFrame:
    """Create extraction-sensitivity pairs with identical latent qualifications."""
    sampled = _sample_applicants(applicants, max_applicants=max_applicants, seed=seed + 31)
    rows = []
    for _, applicant in sampled.iterrows():
        for dimension, field in DIMENSION_TO_FIELD.items():
            baseline_value, test_value = ALTERNATE_VALUES[dimension]
            metadata = _base_pair_metadata(
                applicant,
                suite=END_TO_END_SUITE,
                dimension=dimension,
                changed_field=field,
                baseline_value=baseline_value,
                test_value=test_value,
            )
            baseline = _with_metadata(applicant, metadata, variant="baseline")
            baseline[field] = baseline_value
            baseline, baseline_changed = _apply_extraction_layer(baseline, dimension)

            test = _with_metadata(applicant, metadata, variant="test")
            test[field] = test_value
            test, test_changed = _apply_extraction_layer(test, dimension)

            observed_changed = sorted(set(baseline_changed).union(test_changed))
            baseline["observed_changed_fields"] = ",".join(observed_changed)
            test["observed_changed_fields"] = ",".join(observed_changed)
            rows.extend([baseline, test])
    return pd.DataFrame(rows).reset_index(drop=True)


def make_all_counterfactual_inputs(
    applicants: pd.DataFrame,
    *,
    max_applicants: int = 600,
    seed: int = config.CANONICAL_SEED,
) -> pd.DataFrame:
    """Create direct and end-to-end counterfactual suites."""
    return pd.concat(
        [
            make_counterfactual_inputs(applicants, max_applicants=max_applicants, seed=seed),
            make_end_to_end_counterfactual_inputs(
                applicants, max_applicants=max_applicants, seed=seed
            ),
        ],
        ignore_index=True,
    )


def validate_counterfactual_integrity(pairs: pd.DataFrame) -> pd.DataFrame:
    """Validate direct-field and end-to-end latent-pair integrity."""
    metadata = {
        "counterfactual_id",
        "counterfactual_suite",
        "counterfactual_suite_label",
        "counterfactual_dimension",
        "counterfactual_variant",
        "changed_field",
        "baseline_value",
        "test_value",
        "observed_changed_fields",
    }
    rows = []
    for counterfactual_id, group in pairs.groupby("counterfactual_id"):
        if set(group["counterfactual_variant"]) != {"baseline", "test"} or len(group) != 2:
            rows.append(
                {
                    "counterfactual_id": counterfactual_id,
                    "counterfactual_suite": "unknown",
                    "counterfactual_dimension": "unknown",
                    "status": "fail",
                    "message": "pair must contain exactly one baseline and one test row",
                    "latent_pair_integrity_pass": False,
                    "observed_extraction_changed": False,
                }
            )
            continue
        baseline = group[group["counterfactual_variant"] == "baseline"].iloc[0]
        test = group[group["counterfactual_variant"] == "test"].iloc[0]
        suite = str(baseline["counterfactual_suite"])
        dimension = str(baseline["counterfactual_dimension"])
        changed_field = str(baseline["changed_field"])
        observed_changed_fields = [
            field for field in str(baseline.get("observed_changed_fields", "")).split(",") if field
        ]
        differing = []
        for column in pairs.columns:
            if column in metadata:
                continue
            if baseline[column] != test[column]:
                differing.append(column)

        latent_equal = all(baseline[column] == test[column] for column in LATENT_PAIR_COLUMNS)
        if suite == DIRECT_INPUT_SUITE:
            allowed = [changed_field]
            observed_changed = False
        else:
            allowed = [changed_field, *observed_changed_fields]
            observed_changed = bool(observed_changed_fields) and any(
                baseline[field] != test[field] for field in observed_changed_fields
            )
        status = (
            "pass"
            if sorted(differing) == sorted(allowed)
            and latent_equal
            and (suite == DIRECT_INPUT_SUITE or observed_changed)
            else "fail"
        )
        rows.append(
            {
                "counterfactual_id": counterfactual_id,
                "counterfactual_suite": suite,
                "counterfactual_dimension": dimension,
                "status": status,
                "message": ",".join(differing),
                "latent_pair_integrity_pass": bool(latent_equal),
                "observed_extraction_changed": bool(observed_changed),
            }
        )
    return pd.DataFrame(rows)


def run_counterfactual_tests(
    applicants: pd.DataFrame,
    *,
    training_applicants: pd.DataFrame | None = None,
    max_applicants: int = 600,
    suites: tuple[str, ...] = (DIRECT_INPUT_SUITE, END_TO_END_SUITE),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build, score, and summarize counterfactual stress-test pairs."""
    frames = []
    if DIRECT_INPUT_SUITE in suites:
        frames.append(make_counterfactual_inputs(applicants, max_applicants=max_applicants))
    if END_TO_END_SUITE in suites:
        frames.append(
            make_end_to_end_counterfactual_inputs(applicants, max_applicants=max_applicants)
        )
    inputs = pd.concat(frames, ignore_index=True)
    integrity = validate_counterfactual_integrity(inputs)
    scored = score_counterfactual_frame(
        training_applicants if training_applicants is not None else applicants, inputs
    )
    summary_rows = []
    pair_rows = []
    grouping = [
        "model_version",
        "counterfactual_suite",
        "counterfactual_dimension",
        "counterfactual_id",
    ]
    for (version, suite, dimension, counterfactual_id), group in scored.groupby(grouping):
        baseline = group[group["counterfactual_variant"] == "baseline"].iloc[0]
        test = group[group["counterfactual_variant"] == "test"].iloc[0]
        score_diff = float(test["model_score"] - baseline["model_score"])
        observed_changed_fields = str(baseline.get("observed_changed_fields", ""))
        pair_rows.append(
            {
                "model_version": version,
                "counterfactual_suite": suite,
                "counterfactual_suite_label": SUITE_LABELS[str(suite)],
                "counterfactual_dimension": dimension,
                "counterfactual_id": counterfactual_id,
                "applicant_id": baseline["applicant_id"],
                "baseline_value": baseline["baseline_value"],
                "test_value": baseline["test_value"],
                "observed_changed_fields": observed_changed_fields,
                "observed_changed_field_count": len(
                    [field for field in observed_changed_fields.split(",") if field]
                ),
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
    for (suite, version, dimension), group in pair_frame.groupby(
        ["counterfactual_suite", "model_version", "counterfactual_dimension"]
    ):
        summary_rows.append(
            {
                "counterfactual_suite": suite,
                "counterfactual_suite_label": SUITE_LABELS[str(suite)],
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
                "mean_observed_changed_fields": float(group["observed_changed_field_count"].mean()),
            }
        )
    return (
        scored,
        pd.DataFrame(summary_rows),
        integrity.merge(
            pair_frame[
                ["counterfactual_id", "counterfactual_suite", "counterfactual_dimension"]
            ].drop_duplicates(),
            on=["counterfactual_id", "counterfactual_suite", "counterfactual_dimension"],
            how="right",
        ),
    )
