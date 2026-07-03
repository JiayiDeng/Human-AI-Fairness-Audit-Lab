from __future__ import annotations

import pandas as pd

from hai_audit import config
from hai_audit.data_generation import generate_applicants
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


def test_synthetic_outcome_is_binary(applicants: pd.DataFrame) -> None:
    assert set(applicants["qualified_outcome"].unique()) <= {0, 1}
    assert 0.20 < applicants["qualified_outcome"].mean() < 0.80
