"""Data and decision context page."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hai_audit.views import render_data_context  # noqa: E402


render_data_context()
