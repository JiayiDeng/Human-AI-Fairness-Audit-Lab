"""Smoke-test Streamlit modules by compiling app and page files."""

from __future__ import annotations

import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    files = [ROOT / "app.py", *sorted((ROOT / "pages").glob("*.py"))]
    missing = [path for path in files if not path.exists()]
    if missing:
        raise SystemExit(f"Missing Streamlit files: {missing}")
    for path in files:
        py_compile.compile(str(path), doraise=True)
    print(f"Compiled {len(files)} Streamlit modules.")


if __name__ == "__main__":
    main()
