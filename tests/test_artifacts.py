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
