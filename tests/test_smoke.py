"""Smoke tests: the pipeline output is consistent and the dashboard renders.

    python -m pytest tests -q      (or)      python tests/test_smoke.py

These run against reports/summary.json, so run scripts/run_pipeline.py first.
If that file is missing the tests skip with a readable message instead of
failing with a traceback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SUMMARY_PATH = ROOT / "reports" / "summary.json"
MISSING_SUMMARY = (
    f"reports/summary.json was not found (looked for {SUMMARY_PATH}). "
    "Run `python scripts/run_pipeline.py` first, then re-run the tests."
)


def summary() -> dict:
    """Load the pipeline output, skipping with a clear message when it is absent."""
    if not SUMMARY_PATH.exists():
        if "pytest" in sys.modules:
            import pytest

            pytest.skip(MISSING_SUMMARY)
        raise SystemExit(MISSING_SUMMARY)
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def test_checks_are_reported() -> None:
    names = {check["check"] for check in summary()["checks"]}
    assert {
        "missing_rows",
        "duplicate_rows",
        "conflicting_duplicates",
        "invalid_values",
        "orphan_rows",
    } <= names


def test_every_row_has_a_composite_in_range() -> None:
    for row in summary()["rows"]:
        assert 1.0 <= row["composite"] <= 5.0
        assert row["annotators"] >= 1


def test_agreement_is_in_range() -> None:
    for stats in summary()["agreement"]["per_dimension"].values():
        assert -1.0 <= stats["kappa_quadratic"] <= 1.0
        assert 0 <= stats["exact_agreement"] <= 1


def test_counts_add_up() -> None:
    dataset = summary()["dataset"]
    assert dataset["items"] * 2 == dataset["responses"]
    assert len(summary()["rows"]) == dataset["responses"]


def test_dashboard_renders() -> None:
    summary()  # fail fast (or skip) before the slower render check
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "aqd" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert app.title[0].value.lower().startswith("ai response evaluation")


if __name__ == "__main__":
    if not SUMMARY_PATH.exists():
        print(MISSING_SUMMARY)
        raise SystemExit(2)

    failures = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
            except AssertionError as error:  # pragma: no cover - manual runner
                failures += 1
                print(f"FAIL {name}: {error}")
            else:
                print(f"ok   {name}")
    raise SystemExit(1 if failures else 0)
