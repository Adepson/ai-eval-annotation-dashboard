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
    assert 'class="aqd-cards"' in rendered, "scored responses have no card view"
    assert rendered.count('<li class="aqd-card">') >= len(data["rows"])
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
    assert '[class*="st-key-aqd-grid-"] { display: none; }' in source
    assert "st.download_button" in source

    # the task filter still decides which rows are rendered
    task = sorted({row["task_type"] for row in data["rows"]})[0]
    expected = sum(1 for row in data["rows"] if row["task_type"] == task)
    app.multiselect[0].set_value([task]).run()
    assert not app.exception, app.exception
    filtered = "\n".join(block.value for block in app.markdown)
    assert filtered.count('<li class="aqd-card">') >= expected
    for row in data["rows"]:
        title = f"{row['item_id']} / {row['response_id']}"
        if row["task_type"] == task:
            assert title in filtered
        else:
            assert title not in filtered


def test_every_table_has_a_card_view_with_list_semantics() -> None:
    """Every grid on the page has a labelled card list for narrow viewports.

    The Model comparison and Annotation quality tables are canvas grids too, so
    a phone had to swipe them sideways exactly like the Data grid. Each one now
    ships the same rows as cards, and each card list is a real <ul role="list">
    so assistive technology announces a list and its items, not loose divs.
    """
    summary()
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "aqd" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    rendered = "\n".join(block.value for block in app.markdown)
    for label in (
        "Model comparison",
        "Per response comparison",
        "Structural checks",
        "Coverage per annotator",
        "Agreement by dimension",
        "Scored responses",
    ):
        assert f'<ul class="aqd-cards" role="list" aria-label="{label}"' in rendered, label
    assert rendered.count('class="aqd-cards"') == rendered.count('role="list"')


def test_charts_carry_a_description() -> None:
    """The three report figures must expose real alt text, not an empty image.

    st.image renders an <img> with no alt attribute, so the figures were silent
    to a screen reader. They are inlined with alt text built from the numbers
    each chart plots, which is what this checks: three descriptions, each long
    enough to be a description and each carrying the figures it is describing.
    """
    import re

    summary()
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "aqd" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    rendered = "\n".join(block.value for block in app.markdown)
    alts = re.findall(r'<img class="aqd-figure"[^>]*alt="([^"]+)"', rendered)
    assert len(alts) == 3, f"expected 3 described figures, found {len(alts)}"
    for alt in alts:
        assert len(alt) > 80, alt
        assert any(char.isdigit() for char in alt), alt
    source = (ROOT / "src" / "aqd" / "dashboard.py").read_text(encoding="utf-8")
    assert "st.image(" not in source, "a figure is still rendered without alt text"


def test_breakpoint_comes_from_one_constant() -> None:
    """The CSS breakpoint and CARD_BREAKPOINT_PX must not drift apart."""
    from aqd.dashboard import CARD_BREAKPOINT_PX, GRID_KEY_PREFIX

    source = (ROOT / "src" / "aqd" / "dashboard.py").read_text(encoding="utf-8")
    assert CARD_BREAKPOINT_PX >= 1000, "tablet widths up to 1000px must get cards"
    assert f"@media (max-width: {CARD_BREAKPOINT_PX}px)" in source
    assert GRID_KEY_PREFIX in source


def test_report_adjudication_count_is_interpolated() -> None:
    """The report must state the real adjudication count, not a fixed word.

    The sentence used to say "Six adjudication cases" whatever the data held;
    the demo data has five. This compares the sentence with the count in the
    same pipeline run, so a change in the data cannot leave the prose stale.
    """
    data = summary()
    report = (ROOT / "reports" / "quality_report.md").read_text(encoding="utf-8")
    count = data["adjudication"]["count"]
    assert isinstance(count, int)
    sentence = next(
        line for line in report.splitlines() if "adjudication case" in line
    )
    expected = f"{count} adjudication {'case' if count == 1 else 'cases'}"
    assert expected in sentence, sentence
    lowered = report.lower()
    assert "six adjudication" not in lowered, "the count is hardcoded again"


def test_head_to_head_never_calls_a_missing_score_a_tie() -> None:
    """Wins, ties and skipped items must account for every item exactly once."""
    data = summary()
    head = data["head_to_head"]
    assert len(head["models"]) == 2
    assert (
        head["model_a_wins"] + head["model_b_wins"] + head["ties"] == head["items_compared"]
    )
    assert head["items_compared"] + head["items_not_compared"] == data["dataset"]["items"]
    report = (ROOT / "reports" / "quality_report.md").read_text(encoding="utf-8")
    if head["items_not_compared"]:
        assert "not a tie" in report


def test_comparison_uses_the_data_for_arm_names() -> None:
    """The comparison must not assume the arms are called a/b or Model A/B.

    Two renamed arms and two renamed response ids are compared here: the frame
    has to come back with those names, mark the row with a missing score as not
    comparable instead of a tie, and refuse a dataset that is not two arms.
    """
    import pytest

    from aqd.dashboard import NOT_COMPARABLE, comparison_frame

    rows = [
        {"item_id": "i1", "task_type": "t", "response_id": "x", "model": "Alpha", "composite": 4.0},
        {"item_id": "i1", "task_type": "t", "response_id": "y", "model": "Beta", "composite": 4.0},
        {"item_id": "i2", "task_type": "t", "response_id": "x", "model": "Alpha", "composite": 5.0},
        {"item_id": "i2", "task_type": "t", "response_id": "y", "model": "Beta", "composite": None},
        {"item_id": "i3", "task_type": "t", "response_id": "x", "model": "Alpha", "composite": 2.0},
        {"item_id": "i3", "task_type": "t", "response_id": "y", "model": "Beta", "composite": 4.0},
    ]
    table, labels, not_comparable = comparison_frame({"rows": rows})
    assert labels == ["Alpha", "Beta"]
    assert list(table["Item"]) == ["i1", "i2", "i3"]
    better = dict(zip(table["Item"], table["Better"]))
    assert better["i1"] == "Tie"
    assert better["i2"] == NOT_COMPARABLE
    assert better["i3"] == "Beta"
    assert not_comparable == 1
    with pytest.raises(ValueError):
        comparison_frame({"rows": rows[:1]})


def test_comparison_has_one_row_per_item() -> None:
    """The comparison table must not invent rows for item and task combinations.

    pivot_table(dropna=False) builds the full cross product of the index levels,
    so twenty items across five task types came out as a hundred rows, eighty of
    them blank and labelled not comparable. One row per item is the contract.
    """
    from aqd.dashboard import comparison_frame

    task_types = ["qa", "summary", "extraction", "reasoning", "safety"]
    rows = []
    for number, task in enumerate(task_types):
        for arm in ("x", "y"):
            rows.append(
                {
                    "item_id": f"i{number}",
                    "task_type": task,
                    "response_id": arm,
                    "model": "Alpha" if arm == "x" else "Beta",
                    "composite": 4.0,
                }
            )
    table, labels, not_comparable = comparison_frame({"rows": rows})
    assert labels == ["Alpha", "Beta"]
    assert len(table) == 5, f"{len(table)} rows for 5 items"
    assert list(table["Item"]) == ["i0", "i1", "i2", "i3", "i4"]
    assert not_comparable == 0


def test_tie_threshold_is_defined_once() -> None:
    """The dashboard must reuse the report's tolerance instead of its own copy."""
    from aqd.dashboard import TIE_TOLERANCE as dashboard_tolerance
    from aqd.evaluate import TIE_TOLERANCE

    assert dashboard_tolerance is TIE_TOLERANCE
    source = (ROOT / "src" / "aqd" / "dashboard.py").read_text(encoding="utf-8")
    assert "TIE_TOLERANCE =" not in source, "the dashboard defines its own tolerance"
    assert "> 0.05" not in source and "< -0.05" not in source


def test_annotation_note_describes_the_real_validation() -> None:
    """The Annotation quality note must not misdescribe what is dropped."""
    summary()
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "aqd" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    note = " ".join(block.value for block in app.info)
    assert "03 is accepted as 3" in note, note
    assert "Zero-padded or out-of-range scores are excluded" not in note
    assert "Unscored" in note


def test_every_grid_names_the_canvas_it_focuses() -> None:
    """Each dataframe must name the canvas a keyboard user lands on.

    ``alt`` names the region Streamlit draws around a grid, but the grid puts a
    <canvas> in the tab order and Streamlit never names that canvas, so every
    grid announced itself as a bare "canvas". ``name_data_grids`` copies the
    region name onto the canvas (and onto the grid table Streamlit exposes for
    assistive technology), so this checks three things: every dataframe call
    passes an ``alt``, the naming script is wired into the page, and the script
    does the copying and survives grids that mount later.
    """
    import re

    from aqd.dashboard import GRID_LABEL_SCRIPT

    source = (ROOT / "src" / "aqd" / "dashboard.py").read_text(encoding="utf-8")
    # responsive_table is the only place that renders a grid through **options,
    # and it must pass the name along; every other call names its own grid.
    assert '"alt": aria_label' in source, "responsive_table stopped naming its grid"
    calls = re.findall(r"st\.dataframe\((?:[^()]|\([^()]*\))*\)", source)
    assert calls, "no dataframe calls found"
    for call in calls:
        if "**options" in call:
            continue
        assert "alt=" in call, f"a grid is rendered without alt: {call[:80]}"

    assert "name_data_grids()" in source, "the grid naming step is never called"
    assert 'data-testid="stDataFrameResizable"' in GRID_LABEL_SCRIPT
    assert 'setAttribute("aria-label", name)' in GRID_LABEL_SCRIPT
    assert "MutationObserver" in GRID_LABEL_SCRIPT, "names would not survive a re-render"
    assert 'querySelector("canvas")' in GRID_LABEL_SCRIPT

    # The page has to actually reach the script, not just define it.
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "src" / "aqd" / "dashboard.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception


def test_ci_workflow_runs_the_pipeline_and_the_tests() -> None:
    """A GitHub Actions workflow has to exist and do the same checks by hand."""
    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    assert workflow.exists(), "no CI workflow"
    text = workflow.read_text(encoding="utf-8")
    assert "python scripts/run_pipeline.py" in text
    assert "pytest" in text
    assert "requirements.txt" in text
    assert "reports/summary.json" in text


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
