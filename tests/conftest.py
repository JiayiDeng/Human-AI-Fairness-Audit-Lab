from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hai_audit.data_generation import generate_applicants
from hai_audit.model_simulation import score_model_versions_with_training
from hai_audit.reviewer_simulation import apply_reviewer_decisions


@pytest.fixture(scope="session")
def applicants():
    return generate_applicants(partition="audit")


@pytest.fixture(scope="session")
def training_applicants():
    return generate_applicants(
        n=6000,
        partition="training",
    )


@pytest.fixture(scope="session")
def decisions(applicants, training_applicants):
    return apply_reviewer_decisions(
        score_model_versions_with_training(training_applicants, applicants)
    )
