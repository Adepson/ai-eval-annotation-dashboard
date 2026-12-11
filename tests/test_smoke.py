"""Smoke tests: the pipeline output is consistent and the dashboard renders.

    python -m pytest tests -q      (or)      python tests/test_smoke.py

These run against reports/summary.json, so run scripts/run_pipeline.py first.
If that file is missing the tests fail with a readable message that names the
pipeline command, instead of a bare FileNotFoundError traceback.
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
    """Load the pipeline output, failing with a readable message when it is absent."""
    if not SUMMARY_PATH.exists():
        raise AssertionError(MISSING_SUMMARY)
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


def test_rubric_weights_table_keeps_every_word() -> None:
    """The rubric table wraps its question text, so no cell can be scrolled away.

    It is rendered as HTML rather than st.dataframe because the dataframe grid
    never wraps a cell: at phone widths the Question column sat outside the
    viewport and needed a sideways scroll. This guards the wording and the
    weight values that the table is supposed to show in full.
    """
    summary()
    from streamlit.testing.v1 import AppTest

    from aqd.rubric import DIMENSIONS

    app = AppTest.from_file(str(ROOT / "src" / "aqd" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    rendered = "\n".join(block.value for block in app.markdown)
    assert "aqd-rubric" in rendered, "rubric table is not the wrapping HTML table"
    for dim in DIMENSIONS:
        assert dim.label in rendered
        assert f"{dim.weight:.2f}" in rendered
        assert dim.question in rendered


def test_tab_bar_wraps_instead_of_scrolling() -> None:
    """All five tabs must fit a phone width without a sideways scroll.

    st.tabs renders one flex row with overflow-x: auto, so on a narrow screen
    the strip scrolled and the later tabs sat outside the viewport. The
    dashboard now lets that row wrap under 640px. This asserts the rule is
    still shipped and that all five tab labels still exist.
    """
    summary()
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "aqd" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    rendered = "\n".join(block.value for block in app.markdown)
    assert '[data-testid="stTabs"] [role="tablist"]' in rendered
    assert "flex-wrap: wrap" in rendered
    assert "overflow-x: visible" in rendered
    source = (ROOT / "src" / "aqd" / "dashboard.py").read_text(encoding="utf-8")
    for label in ("Overview", "Model comparison", "Annotation quality", "Disagreement review", "Data"):
        assert f'"{label}"' in source, f"tab label missing: {label}"


def test_scored_responses_cards_keep_every_field() -> None:
    """The Data tab grid becomes labelled cards on a phone, with nothing dropped.

    A canvas dataframe cannot wrap a cell, so at phone widths its eleven
    columns sat outside the viewport. Under 640px the grid is hidden and the
    same filtered rows are rendered as cards. This asserts every row and every
    field survives that swap, so the responsive view is not a summary.
    """
    data = summary()
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "aqd" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    rendered = "\n".join(block.value for block in app.markdown)
    assert "aqd-scored-cards" in rendered, "scored responses have no card view"
    assert rendered.count('<article class="aqd-scored-card">') == len(data["rows"])
    for row in data["rows"]:
        assert f"{row['item_id']} / {row['response_id']}" in rendered
        assert row["model"] in rendered
        assert row["grade"] in rendered
    for label in (
        "Task",
        "Model",
        "Accuracy",
        "Relevance",
        "Instruction following",
        "Composite",
        "Grade",
        "Annotators (complete)",
        "Provisional",
    ):
        assert f"<dt>{label}</dt>" in rendered, f"card field missing: {label}"
    source = (ROOT / "src" / "aqd" / "dashboard.py").read_text(encoding="utf-8")
    assert ".st-key-aqd-scored-grid { display: none; }" in source
    assert "st.download_button" in source

    # the task filter still decides which rows are rendered
    task = sorted({row["task_type"] for row in data["rows"]})[0]
    expected = sum(1 for row in data["rows"] if row["task_type"] == task)
    app.multiselect[0].set_value([task]).run()
    assert not app.exception, app.exception
    filtered = "\n".join(block.value for block in app.markdown)
    assert filtered.count('<article class="aqd-scored-card">') == expected
    for row in data["rows"]:
        title = f"{row['item_id']} / {row['response_id']}"
        if row["task_type"] == task:
            assert title in filtered
        else:
            assert title not in filtered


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
