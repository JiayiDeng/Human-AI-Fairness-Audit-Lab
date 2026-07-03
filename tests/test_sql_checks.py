from __future__ import annotations

import pandas as pd

from hai_audit.validation import run_sql_checks


def test_sql_checks_pass_on_valid_decisions(decisions: pd.DataFrame) -> None:
    checks = run_sql_checks(decisions)
    assert (checks["status"] == "pass").all()


def test_sql_checks_fail_on_duplicate_applicant_version(decisions: pd.DataFrame) -> None:
    corrupted = pd.concat([decisions, decisions.head(1)], ignore_index=True)
    checks = run_sql_checks(corrupted)
    duplicate = checks[checks["check"] == "unique_applicant_by_model_version"].iloc[0]
    assert duplicate["status"] == "fail"
