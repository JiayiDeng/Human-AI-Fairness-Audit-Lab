"""Streamlit entry point for the Human-AI Fairness Audit Lab."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hai_audit.views import render_executive_summary  # noqa: E402


render_executive_summary()
