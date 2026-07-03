from __future__ import annotations

import json
import py_compile

import pandas as pd

from hai_audit import config
from hai_audit.validation import validate_required_artifacts


def test_generated_scorecard_schema_if_present() -> None:
    path = config.REPORTS_DIR / "scorecard.json"
    if not path.exists():
        return
    payload = json.loads(path.read_text())
    assert {"disclosure", "headline", "monitoring", "artifact_files"}.issubset(payload)


def test_required_documentation_files_exist_after_build() -> None:
    artifacts = validate_required_artifacts()
    if (config.REPORTS_DIR / "scorecard.json").exists():
        assert (artifacts["status"] == "pass").all()


def test_streamlit_modules_compile() -> None:
    files = [config.ROOT / "app.py", *sorted((config.ROOT / "pages").glob("*.py"))]
    for path in files:
        py_compile.compile(str(path), doraise=True)


def test_group_metric_artifact_schema_if_present() -> None:
    path = config.METRICS_DIR / "group_metrics.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    assert {"decision_mode", "attribute", "group", "selection_rate"}.issubset(frame.columns)


def test_readme_live_url_and_v2_doc_if_present() -> None:
    readme = (config.ROOT / "README.md").read_text()
    assert "https://human-ai-fairness-audit-lab.streamlit.app/" in readme
    assert "not deployed from this local build" not in readme
    assert (config.DOCS_DIR / "METHODOLOGICAL_REVIEW_V2.md").exists()


def test_workflow_artifact_probability_metrics_if_present() -> None:
    path = config.METRICS_DIR / "overall_metrics.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    workflow = frame[
        frame["decision_mode"].isin(["human_only", "assisted_v1_baseline", "assisted_v2_mitigated"])
    ]
    assert workflow[["roc_auc", "log_loss", "brier_score"]].isna().all().all()
