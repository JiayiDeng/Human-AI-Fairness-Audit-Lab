from __future__ import annotations

import pandas as pd

from hai_audit import config
from hai_audit.data_generation import generate_applicants, generate_partitioned_applicants
from hai_audit.model_simulation import (
    score_model_versions,
    score_model_versions_with_training,
    train_model_bundle,
)
from hai_audit.schemas import category_violations, feature_manifest
from hai_audit.validation import assert_no_real_contact_fields


def test_generation_is_deterministic_for_canonical_seed() -> None:
    first = generate_applicants(seed=config.CANONICAL_SEED)
    second = generate_applicants(seed=config.CANONICAL_SEED)
    pd.testing.assert_frame_equal(first, second)


def test_expected_row_count_and_unique_ids(applicants: pd.DataFrame) -> None:
    assert len(applicants) == config.N_APPLICANTS
    assert applicants["applicant_id"].is_unique


def test_no_contact_like_fields(applicants: pd.DataFrame) -> None:
    assert_no_real_contact_fields(applicants)


def test_valid_categories_and_intersection(applicants: pd.DataFrame) -> None:
    assert category_violations(applicants) == {}
    expected = applicants["gender_group"] + " x " + applicants["race_ethnicity_group"]
    assert (applicants["intersection_group"] == expected).all()


def test_protected_fields_excluded_from_model_manifest() -> None:
    manifest = feature_manifest()
    protected = set(config.AUDIT_ONLY_FEATURES)
    assert protected.isdisjoint(manifest["model_v1_features"])
    assert protected.isdisjoint(manifest["model_v2_features"])


def test_audit_only_fields_do_not_change_model_scores(
    applicants: pd.DataFrame, training_applicants: pd.DataFrame
) -> None:
    baseline = applicants.head(1).copy()
    changed = baseline.copy()
    changed["applicant_id"] = "APP-AUDIT-ONLY-CHECK"
    changed["gender_group"] = "Nonbinary"
    changed["race_ethnicity_group"] = "Black"
    changed["age_band"] = "Age_45_plus"
    changed["intersection_group"] = "Nonbinary x Black"

    scored = score_model_versions_with_training(training_applicants, pd.concat([baseline, changed]))
    for version, version_scores in scored.groupby("model_version"):
        assert version_scores["model_score"].nunique() == 1, version
        assert version_scores["model_recommendation"].nunique() == 1, version


def test_synthetic_outcome_is_binary(applicants: pd.DataFrame) -> None:
    assert set(applicants["qualified_outcome"].unique()) <= {0, 1}
    assert 0.20 < applicants["qualified_outcome"].mean() < 0.80


def test_partitioned_generation_has_required_sizes_and_labels() -> None:
    partitions = generate_partitioned_applicants()
    assert len(partitions["training"]) == config.N_TRAINING_APPLICANTS
    assert len(partitions["validation"]) == config.N_VALIDATION_APPLICANTS
    assert len(partitions["audit"]) == config.N_AUDIT_APPLICANTS
    assert len(partitions["monitoring"]) == config.N_MONITORING_APPLICANTS
    for name, frame in partitions.items():
        assert set(frame["data_partition"]) == {name}


def test_partition_applicant_ids_do_not_overlap() -> None:
    partitions = generate_partitioned_applicants()
    seen: set[str] = set()
    for frame in partitions.values():
        ids = set(frame["applicant_id"])
        assert seen.isdisjoint(ids)
        seen.update(ids)


def test_training_fit_rejects_audit_partition(applicants: pd.DataFrame) -> None:
    try:
        train_model_bundle(applicants)
    except ValueError as exc:
        assert "training partition" in str(exc)
    else:
        raise AssertionError("audit partition should not be accepted for model fitting")


def test_score_model_versions_compatibility_helper_rejects_audit_partition(
    applicants: pd.DataFrame,
) -> None:
    try:
        score_model_versions(applicants)
    except ValueError as exc:
        assert "training partition" in str(exc)
    else:
        raise AssertionError("self-fitting an audit frame should fail")


def test_training_only_scoring_records_training_metadata(
    applicants: pd.DataFrame, training_applicants: pd.DataFrame
) -> None:
    scored = score_model_versions_with_training(training_applicants, applicants.head(5))
    assert set(scored["training_partition"]) == {"training"}
    assert set(scored["training_row_count"]) == {len(training_applicants)}
    assert set(scored["data_partition"]) == {"audit"}


def test_v2_model_features_exclude_problematic_context_and_audit_fields() -> None:
    manifest = feature_manifest()
    forbidden = set(config.V2_FORBIDDEN_FEATURES)
    assert forbidden.isdisjoint(manifest["model_v2_features"])
    assert {"career_gap_months", "resume_completeness"}.isdisjoint(manifest["model_v2_features"])


def test_synthetic_criterion_manifest_excludes_proxy_and_context_fields() -> None:
    manifest = feature_manifest()
    criterion_inputs = set(manifest["criterion_input_fields"])
    excluded = set(config.PROXY_FEATURES + config.PROBLEMATIC_CONTEXT_FEATURES)
    excluded.update(config.AUDIT_ONLY_FEATURES)
    assert criterion_inputs.isdisjoint(excluded)
