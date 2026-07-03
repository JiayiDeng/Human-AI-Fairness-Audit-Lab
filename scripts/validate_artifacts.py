"""Validate generated artifacts and documentation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from hai_audit import config  # noqa: E402
from hai_audit.validation import (  # noqa: E402
    run_sql_checks,
    validate_counterfactual_pairs,
    validate_required_artifacts,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def main() -> None:
    decisions_path = config.PROCESSED_DIR / "decisions.csv"
    _require(decisions_path.exists(), "Missing processed decisions. Run generation first.")
    decisions = pd.read_csv(decisions_path)

    sql_checks = run_sql_checks(decisions)
    _require((sql_checks["status"] == "pass").all(), sql_checks.to_string(index=False))

    integrity = pd.read_csv(config.REPORTS_DIR / "counterfactual_integrity.csv")
    validate_counterfactual_pairs(integrity)
    monitoring_integrity = pd.read_csv(
        config.REPORTS_DIR / "monitoring_counterfactual_integrity.csv"
    )
    validate_counterfactual_pairs(monitoring_integrity)

    artifacts = validate_required_artifacts()
    _require((artifacts["status"] == "pass").all(), artifacts.to_string(index=False))

    scorecard = json.loads((config.REPORTS_DIR / "scorecard.json").read_text())
    for key in ["disclosure", "headline", "monitoring", "artifact_files"]:
        _require(key in scorecard, f"Scorecard missing key: {key}")

    readme = (config.ROOT / "README.md").read_text()
    _require(
        "https://human-ai-fairness-audit-lab.streamlit.app/" in readme,
        "README must include the configured Streamlit live-demo URL.",
    )
    _require(
        "not deployed from this local build" not in readme,
        "README still contains stale undeployed wording.",
    )
    _require("Synthetic-data/non-hiring disclosure" in readme, "README disclosure missing.")
    _require("http://example" not in readme.lower(), "README contains fabricated example URL.")

    docs_required_sections = {
        "FAIRNESS_TEST_PLAN.md": ["Decision Context", "Metrics and Rationale", "Limitations"],
        "DATASET_CARD.md": ["Synthetic Origin", "Schema", "Prohibited Use"],
        "MODEL_CARD.md": ["Purpose", "Feature Manifest", "Counterfactual Results"],
        "AUDIT_REPORT.md": ["Executive Summary", "Methods", "Recommendations"],
        "MONITORING_PLAN.md": ["Metrics", "Configurable Thresholds", "Escalation"],
        "DECISION_LOG.md": ["Synthetic-Only Boundary", "No Single Fairness Metric"],
        "LIMITATIONS.md": ["Methodological Limitations", "Legal Limitations"],
        "THREE_MINUTE_DEMO.md": ["0:00-0:30 Context", "2:25-3:00 Mitigation"],
        "METHODOLOGICAL_REVIEW_V2.md": ["Leakage Fix", "Feature and Criterion Governance"],
    }
    for filename, sections in docs_required_sections.items():
        text = (config.DOCS_DIR / filename).read_text()
        for section in sections:
            _require(section in text, f"{filename} missing section {section}")

    print("Artifact validation passed.")


if __name__ == "__main__":
    main()
