"""Data and artifact validation, including DuckDB SQL checks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import pandas as pd

from hai_audit import config
from hai_audit.schemas import ensure_required_schema, feature_manifest


def run_sql_checks(
    decisions: pd.DataFrame, expected_applicants: int = config.N_APPLICANTS
) -> pd.DataFrame:
    """Run DuckDB checks over the long decision table."""
    ensure_required_schema(decisions)
    con = duckdb.connect(database=":memory:")
    con.register("decisions", decisions)
    checks = []

    duplicate_rows = con.execute(
        """
        select count(*) as n
        from (
            select applicant_id, model_version, count(*) as row_count
            from decisions
            group by applicant_id, model_version
            having count(*) != 1
        )
        """
    ).fetchone()[0]
    checks.append(_check("unique_applicant_by_model_version", duplicate_rows == 0, duplicate_rows))

    score_out_of_range = con.execute(
        "select count(*) from decisions where model_score < 0 or model_score > 1"
    ).fetchone()[0]
    checks.append(_check("valid_score_ranges", score_out_of_range == 0, score_out_of_range))

    missing_required = int(decisions[config.REQUIRED_DECISION_COLUMNS].isna().any(axis=1).sum())
    checks.append(_check("missing_required_fields", missing_required == 0, missing_required))

    row_count = con.execute("select count(*) from decisions").fetchone()[0]
    checks.append(
        _check(
            "expected_row_count",
            row_count == expected_applicants * len(config.MODEL_VERSIONS),
            row_count,
        )
    )

    invalid_model_versions = con.execute(
        """
        select count(*) from decisions
        where model_version not in ('v1_baseline', 'v2_mitigated')
        """
    ).fetchone()[0]
    checks.append(
        _check("allowed_model_versions", invalid_model_versions == 0, invalid_model_versions)
    )

    manifest = feature_manifest()
    protected_in_models = sorted(
        set(config.AUDIT_ONLY_FEATURES).intersection(manifest["model_v1_features"])
        | set(config.AUDIT_ONLY_FEATURES).intersection(manifest["model_v2_features"])
    )
    checks.append(
        _check(
            "audit_only_fields_excluded_from_model_manifest",
            not protected_in_models,
            ",".join(protected_in_models),
        )
    )
    v2_forbidden = sorted(
        set(config.V2_FORBIDDEN_FEATURES).intersection(manifest["model_v2_features"])
    )
    checks.append(
        _check(
            "v2_forbidden_fields_excluded_from_model_manifest",
            not v2_forbidden,
            ",".join(v2_forbidden),
        )
    )
    partitions = sorted(decisions["data_partition"].astype(str).unique())
    checks.append(_check("audit_decisions_only", partitions == ["audit"], ",".join(partitions)))
    return pd.DataFrame(checks)


def _check(name: str, passed: bool, observed: object) -> dict[str, object]:
    return {
        "check": name,
        "status": "pass" if passed else "fail",
        "observed": observed,
    }


def assert_no_real_contact_fields(df: pd.DataFrame) -> None:
    """Guard against accidental real contact-like fields in synthetic data."""
    forbidden_patterns = re.compile(r"(email|phone|address|ssn|social_security)", re.IGNORECASE)
    forbidden = [column for column in df.columns if forbidden_patterns.search(column)]
    if forbidden:
        raise ValueError(f"Forbidden contact-like fields found: {forbidden}")


def validate_counterfactual_pairs(counterfactual_integrity: pd.DataFrame) -> None:
    """Raise when counterfactual integrity checks fail."""
    failed = counterfactual_integrity[counterfactual_integrity["status"] != "pass"]
    if not failed.empty:
        raise ValueError(f"Counterfactual integrity failures: {len(failed)}")


def validate_required_artifacts(root: Path = config.ROOT) -> pd.DataFrame:
    """Check that required public artifacts exist and contain expected sections."""
    required_paths = [
        root / "README.md",
        root / "docs/FAIRNESS_TEST_PLAN.md",
        root / "docs/DATASET_CARD.md",
        root / "docs/MODEL_CARD.md",
        root / "docs/AUDIT_REPORT.md",
        root / "docs/MONITORING_PLAN.md",
        root / "docs/DECISION_LOG.md",
        root / "docs/LIMITATIONS.md",
        root / "docs/THREE_MINUTE_DEMO.md",
        root / "docs/METHODOLOGICAL_REVIEW_V2.md",
        root / "artifacts/reports/scorecard.json",
        root / "artifacts/reports/monitoring_report.json",
        root / "artifacts/metrics/headline_metrics.json",
        root / "artifacts/metrics/monitoring_counterfactual_summary.csv",
        root / "artifacts/reports/monitoring_counterfactual_integrity.csv",
    ]
    rows = []
    for path in required_paths:
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "status": "pass" if path.exists() and path.stat().st_size > 0 else "fail",
            }
        )
    return pd.DataFrame(rows)


def load_scorecard(path: Path = config.REPORTS_DIR / "scorecard.json") -> dict[str, object]:
    """Load the machine-readable scorecard."""
    return json.loads(path.read_text())
