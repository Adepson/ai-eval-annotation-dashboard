"""Streamlit dashboard for the evaluation run.

    streamlit run src/aqd/dashboard.py

It reads reports/summary.json, which scripts/run_pipeline.py writes, and the
project files under data/. Nothing is recomputed here, so the dashboard can
never disagree with the report.
"""

from __future__ import annotations

import base64
import json
import sys
from html import escape
from pathlib import Path
from typing import Sequence

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aqd.evaluate import TIE_TOLERANCE  # noqa: E402
from aqd.rubric import DIMENSIONS, PASS_THRESHOLD  # noqa: E402

SUMMARY_PATH = ROOT / "reports" / "summary.json"
ITEMS_PATH = ROOT / "data" / "demo_items.jsonl"
FIGURES = ROOT / "reports" / "figures"

DIMENSION_LABELS = {dim.name: dim.label for dim in DIMENSIONS}

# Tables become cards at or below this width. It is one number so the stylesheet,
# the tests and the layout check cannot drift apart: the Data grid needs about
# 950px for its eleven columns, and it overflowed from 641px up to 1000px.
CARD_BREAKPOINT_PX = 1000
GRID_KEY_PREFIX = "aqd-grid-"
NOT_COMPARABLE = "Not comparable"


@st.cache_data
def load_summary(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def load_items(path: str) -> dict[str, dict]:
    items = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                items[record["item_id"]] = record
    return items


def main() -> None:
    st.set_page_config(page_title="AI Response Evaluation Dashboard", layout="wide")

    if not SUMMARY_PATH.exists():
        st.error(
            "reports/summary.json is missing. Run `python scripts/run_pipeline.py` first, "
            "then reload this page."
        )
        return

    summary = load_summary(str(SUMMARY_PATH))
    items = load_items(str(ITEMS_PATH))
    rows = pd.DataFrame(summary["rows"])

    st.title("AI response evaluation and annotation quality")
    meta = summary["meta"]
    provenance = (
        f"generated {meta['generated_at']}"
        if meta.get("generated_at")
        else f"built from inputs fingerprint {meta.get('source_fingerprint', 'unknown')}"
    )
    st.caption(
        f"Demo data, {provenance}. "
        "The model responses and annotations here are examples that ship with the project."
    )

    dataset = summary["dataset"]
    agreement = summary["agreement"]
    models = summary["ranking"]
    top_model = models[0] if models else "n/a"

    top = st.columns(5)
    top[0].metric("Items", dataset["items"])
    top[1].metric("Annotated responses", dataset["responses"])
    top[2].metric("Completeness", f"{dataset['completeness']:.0%}")
    top[3].metric("Mean kappa", f"{agreement['mean_kappa']:.2f}")
    top[4].metric("Needs adjudication", summary["adjudication"]["count"])

    tabs = st.tabs(
        ["Overview", "Model comparison", "Annotation quality", "Disagreement review", "Data"]
    )

    with tabs[0]:
        st.subheader("What the rubric says")

        figure_block(FIGURES / "scores_by_model.png", scores_by_model_alt(summary))

        # The comparison table used to sit in a narrow column beside the chart.
        # Four columns did not fit there: at an 820px viewport the container was
        # about 305px wide and the last column ("Provisional") needed a sideways
        # scroll to read. It now takes the full width of the tab and every column
        # is pinned small, which also keeps it inside a phone-width viewport.
        st.markdown("**Model comparison**")
        table = pd.DataFrame(
            [
                {
                    "Model": model,
                    "Composite": summary["models"][model]["mean_composite"],
                    "Pass rate": f"{summary['models'][model]['pass_rate']:.0%}",
                    "Provisional": summary["models"][model]["provisional"],
                }
                for model in models
            ]
        )
        responsive_table(
            table,
            key="models",
            aria_label="Model comparison",
            title_columns=("Model",),
            column_config={
                "Model": st.column_config.TextColumn("Model", width="small"),
                "Composite": st.column_config.NumberColumn(
                    "Composite", format="%.2f", width="small"
                ),
                "Pass rate": st.column_config.TextColumn("Pass rate", width="small"),
                "Provisional": st.column_config.NumberColumn("Provisional", format="%d", width="small"),
            },
        )
        st.caption(
            f"Composite is the weighted mean score out of 5. Highest: {top_model}. "
            f"Pass threshold is {PASS_THRESHOLD}."
        )

        st.markdown("**Rubric weights**")
        st.markdown(rubric_weights_html(), unsafe_allow_html=True)

        figure_block(FIGURES / "composite_distribution.png", composite_distribution_alt(summary))

    with tabs[1]:
        st.subheader("Head to head")
        head = summary["head_to_head"]
        columns = st.columns(3)
        columns[0].metric(f"{head['models'][0]} wins", head["model_a_wins"])
        columns[1].metric(f"{head['models'][1]} wins", head["model_b_wins"])
        columns[2].metric("Ties", head["ties"])

        chart_rows = []
        for dim in DIMENSIONS:
            for model in models:
                chart_rows.append(
                    {
                        "Dimension": dim.label,
                        "Model": model,
                        "Mean score": summary["models"][model][f"mean_{dim.name}"],
                    }
                )
        chart = pd.DataFrame(chart_rows).pivot(
            index="Dimension", columns="Model", values="Mean score"
        )
        st.markdown("**Mean score by dimension**")
        # Explicit axis config: st.bar_chart truncates long dimension names
        # ("Instruction follow...") because of Altair's default label limit.
        chart_long = chart.reset_index().melt(
            id_vars="Dimension", var_name="Model", value_name="Mean score"
        )
        st.altair_chart(
            alt.Chart(chart_long)
            .mark_bar()
            .encode(
                y=alt.Y("Dimension:N", title=None, axis=alt.Axis(labelLimit=400)),
                yOffset="Model:N",
                x=alt.X("Mean score:Q", scale=alt.Scale(domain=[0, 5])),
                color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["Dimension:N", "Model:N", "Mean score:Q"],
            )
            .properties(height=300, description=dimension_chart_description(summary)),
            width="stretch",
        )

        st.markdown("**Mean score by task type**")
        task_rows = []
        for task_type, stats in summary["by_task_type"].items():
            for model, value in stats["mean_by_model"].items():
                task_rows.append({"Task type": task_type, "Model": model, "Mean composite": value})
        st.dataframe(
            pd.DataFrame(task_rows).pivot(index="Task type", columns="Model", values="Mean composite"),
            width="stretch",
            alt="Mean composite score by task type and model",
        )

        st.markdown("**Does the ranking depend on one annotator?**")
        sensitivity = pd.DataFrame(summary["annotator_sensitivity"]).T
        st.dataframe(
            sensitivity.round(2),
            width="stretch",
            alt="Model means recomputed with each annotator left out",
        )
        st.caption(
            "Each row recomputes the model means using only that annotator's scores. "
            "If the ranking flips, the conclusion rests on one person's judgement."
        )

        st.markdown("**Per response**")
        try:
            comparison, arm_labels, not_comparable = comparison_frame(summary)
        except ValueError as error:
            st.warning(f"The per-response comparison needs exactly two response arms. {error}")
        else:
            responsive_table(
                comparison.round(2),
                key="per-response",
                aria_label="Per response comparison",
                title_columns=("Item",),
                height=420,
            )
            note = (
                f"Difference is {arm_labels[0]} minus {arm_labels[1]}. A gap of "
                f"{TIE_TOLERANCE} or less counts as a tie, the same tolerance the report uses."
            )
            if not_comparable:
                note += (
                    f" {not_comparable} row(s) read {NOT_COMPARABLE} because one arm has no valid "
                    "composite score there; a missing score is not a tie, and those rows are left "
                    "out of the head-to-head counts above."
                )
            st.caption(note)

    with tabs[2]:
        st.subheader("Structural checks")
        checks = pd.DataFrame(
            [
                {
                    "Check": check["check"],
                    "Status": "FAIL" if check["severity"] == "fail" else "pass",
                    "Count": check["count"],
                    "Detail": check["message"],
                }
                for check in summary["checks"]
            ]
        )
        # The table is the desktop presentation; the cards below are the narrow
        # one. Wrapping it in the same keyed container the grids use lets the
        # shared media query hide it at or below CARD_BREAKPOINT_PX, so the
        # checks are never shown twice (QA saw the table and the cards together
        # at every width up to 1000px).
        with st.container(key=f"{GRID_KEY_PREFIX}structural-checks"):
            st.table(
                checks.style.set_properties(**{"white-space": "pre-wrap", "text-align": "left"})
            )
        st.markdown(
            records_cards_html(
                checks,
                aria_label="Structural checks",
                title_columns=("Check",),
                subtitle_column="Status",
                wide_columns=("Detail",),
            ),
            unsafe_allow_html=True,
        )

        st.subheader("Coverage per annotator")
        coverage = pd.DataFrame(
            [
                {
                    "Annotator": annotator_id,
                    "Rows received": stats["rows_received"],
                    "Rows fully scored": stats["rows_fully_scored"],
                    "Coverage": f"{stats['coverage']:.0%}",
                }
                for annotator_id, stats in summary["per_annotator"].items()
            ]
        )
        responsive_table(
            coverage,
            key="coverage",
            aria_label="Coverage per annotator",
            title_columns=("Annotator",),
        )

        st.subheader("Agreement")
        figure_block(FIGURES / "agreement_by_dimension.png", agreement_alt(summary))
        agreement_table = pd.DataFrame(
            [
                {
                    "Dimension": DIMENSION_LABELS[dim],
                    "Pairs": stats["pairs"],
                    "Exact": f"{stats['exact_agreement']:.0%}",
                    "Within 1": f"{stats['within_one']:.0%}",
                    "Mean abs. diff": round(stats["mean_abs_diff"], 2),
                    "Kappa": round(stats["kappa_quadratic"], 2),
                }
                for dim, stats in agreement["per_dimension"].items()
            ]
        )
        responsive_table(
            agreement_table,
            key="agreement",
            aria_label="Agreement by dimension",
            title_columns=("Dimension",),
        )

        st.info(
            "Scores are validated one field at a time. A value is kept when it reads as a whole "
            "number from 1 to 5, so a zero-padded entry such as 03 is accepted as 3. A blank, "
            "non-numeric, fractional or out-of-range value is dropped from that dimension only: "
            "the other dimensions on the row still count, and the dimension average uses whatever "
            "valid scores are left. A response whose three dimensions do not all keep at least one "
            "valid score is left Unscored with no composite, never counted as a zero. Duplicate "
            "submissions are collapsed to the first one (a conflicting duplicate keeps its first "
            "copy and is flagged for review), and rows pointing at unknown items are dropped "
            "before anything is scored. Every one of those decisions is counted in the checks "
            "above."
        )

    with tabs[3]:
        st.subheader("Responses the annotators disagree about")
        queue = summary["adjudication"]["items"]
        if not queue:
            st.success("No response exceeds the disagreement threshold.")
        else:
            options = [
                f"{row['item_id']} / {row['response_id']} / {row['model']} (gap {row['max_gap']})"
                for row in queue
            ]
            selected = st.selectbox("Pick a response to review", options)
            entry = queue[options.index(selected)]
            item = items.get(entry["item_id"], {})

            st.markdown(f"**Prompt ({entry['task_type']})**")
            st.write(item.get("prompt", "Prompt not found"))
            if item.get("key_fact"):
                st.caption(f"Reference point used while writing the rubric: {item['key_fact']}")

            for response in item.get("responses", []):
                if response["response_id"] != entry["response_id"]:
                    continue
                st.markdown(f"**Response from {response['model']}**")
                st.write(response["text"])

            st.markdown("**Annotator scores**")
            score_table = pd.DataFrame(entry["scores"]).T.rename(columns=DIMENSION_LABELS)
            score_table.index.name = "Annotator"
            responsive_table(
                score_table.reset_index(),
                key="annotator-scores",
                aria_label="Annotator scores",
                title_columns=("Annotator",),
            )
            st.caption(
                "Conflicting dimensions: "
                + ", ".join(DIMENSION_LABELS[name] for name in entry["dimensions_in_conflict"])
                + ". These rows stay provisional until a human adjudicates them."
            )

            st.markdown("**How I would adjudicate this one**")
            st.write(adjudication_note(entry, item))

    with tabs[4]:
        st.subheader("Scored responses")
        display = rows[
            [
                "item_id",
                "task_type",
                "response_id",
                "model",
                "accuracy",
                "relevance",
                "instruction_following",
                "composite",
                "grade",
                "annotators",
                "provisional",
            ]
        ].rename(
            columns={
                "item_id": "Item",
                "task_type": "Task",
                "response_id": "Response",
                "model": "Model",
                "accuracy": "Accuracy",
                "relevance": "Relevance",
                "instruction_following": "Instruction following",
                "composite": "Composite",
                "grade": "Grade",
                "annotators": "Annotators (complete)",
                "provisional": "Provisional",
            }
        )
        task_filter = st.multiselect(
            "Filter by task type", sorted(display["Task"].unique()), default=sorted(display["Task"].unique())
        )
        filtered = display[display["Task"].isin(task_filter)]
        responsive_table(
            filtered,
            key="scored",
            aria_label="Scored responses",
            title_columns=("Item", "Response"),
            height=520,
        )
        st.caption(
            "Annotators (complete) counts annotators who scored all three dimensions on that "
            "response. The dimension averages use every valid score, so a response can have a "
            "composite while this count is 1."
        )
        st.download_button(
            "Download this table as CSV",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name="scored_responses.csv",
            mime="text/csv",
        )

    # Last, once every tab has been built: name the canvas inside each grid.
    # Streamlit names the region around a grid from `alt` but never the canvas
    # that takes keyboard focus, so this is what makes each grid announce itself.
    name_data_grids()


DASHBOARD_CSS = """
<style>
/* The five tabs are one flex row with overflow-x: auto, so on a phone the
   strip scrolls sideways and the last tabs sit outside the viewport. Under
   640px let the row wrap instead: every tab stays visible and reachable, and
   the strip never needs a horizontal scroll. Above 640px nothing changes.
   These rules ride along with the rubric table's style block because a style
   element applies to the whole document, and reusing it avoids dropping a
   stray empty container above the tabs. */
@media (max-width: 640px) {
  [data-testid="stTabs"] [role="tablist"] {
    flex-wrap: wrap !important;
    overflow-x: visible !important;
    row-gap: 0.1rem;
    column-gap: 1rem;
  }
  [data-testid="stTabs"] [role="tab"] {
    flex: 0 1 auto;
  }
}
.aqd-rubric-wrap { width: 100%; max-width: 100%; }
table.aqd-rubric {
  width: 100%;
  max-width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
  font-size: 0.9rem;
  line-height: 1.4;
}
table.aqd-rubric th,
table.aqd-rubric td {
  text-align: left;
  vertical-align: top;
  padding: 0.45rem 0.5rem;
  border-bottom: 1px solid rgba(49, 51, 63, 0.15);
  white-space: normal;
  overflow-wrap: break-word;
  word-break: normal;
  hyphens: manual;
}
table.aqd-rubric th { font-weight: 600; }
table.aqd-rubric col.aqd-col-dim { width: 30%; }
table.aqd-rubric col.aqd-col-weight { width: 13%; }
table.aqd-rubric col.aqd-col-question { width: 57%; }
@media (max-width: 640px) {
  table.aqd-rubric,
  table.aqd-rubric tbody,
  table.aqd-rubric tr,
  table.aqd-rubric td { display: block; width: 100%; }
  table.aqd-rubric colgroup,
  table.aqd-rubric thead { display: none; }
  table.aqd-rubric tr {
    box-sizing: border-box;
    border: 1px solid rgba(49, 51, 63, 0.2);
    border-radius: 0.5rem;
    padding: 0.55rem 0.7rem;
    margin: 0 0 0.55rem;
  }
  table.aqd-rubric tr:last-child { margin-bottom: 0; }
  table.aqd-rubric td {
    box-sizing: border-box;
    border: 0;
    padding: 0;
  }
  table.aqd-rubric td.aqd-dim { font-weight: 600; }
  table.aqd-rubric td.aqd-weight {
    font-size: 0.8rem;
    opacity: 0.75;
    margin: 0.1rem 0 0.35rem;
  }
  table.aqd-rubric td.aqd-weight::before { content: "weight "; }
  table.aqd-rubric td.aqd-question { font-size: 0.85rem; }
}
/* Every responsive table here is a canvas dataframe (or an st.table) above the
   breakpoint and a list of labelled cards at or below it. A canvas grid cannot
   wrap a cell, so on a tablet or a phone its columns sit outside the viewport
   and the grid needs a sideways swipe: the Data grid needed one from 641px up
   to 1000px, and the Model comparison and Annotation quality tables did at
   every phone width. Both views are built from the same frame, so no row or
   field is dropped, and the filters and the CSV download keep working. Above
   the breakpoint the grid is untouched, so the desktop view is unchanged.
   The 1000px below must equal CARD_BREAKPOINT_PX; tests/test_smoke.py checks it. */
.aqd-figure { display: block; width: 100%; max-width: 100%; height: auto; }
/* Streamlit's dataframe is a canvas with tabindex=0 that painted nothing when
   it took focus: a whole-grid screenshot diff measured 0 to 2 changed pixels on
   a 117,390-pixel grid, so a keyboard user could not see where focus had gone.
   The ring is drawn inside the box (negative offset) because the grid clips its
   overflow; #b3122a measures about 7.8:1 against white, above the 3:1 floor for
   a focus indicator. */
[data-testid="data-grid-canvas"]:focus-visible {
  outline: 3px solid #b3122a;
  outline-offset: -3px;
}
/* Streamlit clips a metric label with text-overflow: ellipsis inside a fixed
   column, so at 641px "Annotated responses" and "Needs adjudication" were cut
   to "Annotated respons…" and "Needs adjudicat…". Let the label wrap onto a
   second line instead: the full label is always readable, no width is wasted,
   and nothing changes above the point where the label already fitted. */
[data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] {
  white-space: normal;
  overflow: visible;
  text-overflow: clip;
  overflow-wrap: anywhere;
}
/* Streamlit paints caption text at 0.6 opacity, which measured 3.9:1 against
   the page background: below the 4.5:1 AA floor for body text. 0.85 keeps the
   de-emphasised look and measures above 8:1 on the light theme. */
[data-testid="stCaptionContainer"] { opacity: 0.85; }
.aqd-cards { display: none; list-style: none; margin: 0; padding: 0; }
@media (max-width: 1000px) {
  [class*="st-key-aqd-grid-"] { display: none; }
  .aqd-cards { display: block; }
  .aqd-card {
    box-sizing: border-box;
    border: 1px solid rgba(49, 51, 63, 0.2);
    border-radius: 0.5rem;
    padding: 0.6rem 0.75rem;
    margin: 0 0 0.6rem;
  }
  .aqd-card:last-child { margin-bottom: 0; }
  .aqd-card-head {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.35rem;
    margin-bottom: 0.45rem;
  }
  .aqd-card-title { font-weight: 600; overflow-wrap: anywhere; }
  .aqd-card-sub { font-size: 0.8rem; opacity: 0.75; }
  .aqd-card-fields {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 0.3rem 0.6rem;
    margin: 0;
  }
  .aqd-card-fields > div { min-width: 0; }
  .aqd-card-fields dt {
    font-size: 0.72rem;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    /* 0.6 measured 3.9:1 against the page background, under the 4.5:1 AA floor
       for text this small. 0.85 measures above 8:1 and still reads as a label. */
    opacity: 0.85;
    margin: 0;
  }
  .aqd-card-fields dd {
    margin: 0;
    font-size: 0.9rem;
    overflow-wrap: break-word;
  }
  .aqd-card-fields > div.aqd-wide { grid-column: 1 / -1; }
}
</style>
"""

# Streamlit's dataframe renders a <canvas> and names the <div role="region">
# around it from the `alt` argument, but the canvas itself stays unnamed and the
# canvas is the element the grid puts in the tab order. A keyboard or screen
# reader user tabbing into any grid therefore landed on a bare "canvas" with no
# name at all, on every tab. `alt` cannot fix that from Python: Streamlit only
# reads it for the region wrapper.
#
# This helper copies the region's name onto the canvas inside it, and onto the
# grid table Streamlit renders for assistive technology, which is also unnamed.
# It matches each canvas to its own wrapper, so it never depends on the order
# grids happen to render in, and a MutationObserver re-applies the names when a
# grid is re-mounted: Streamlit only mounts a tab's grid when that tab becomes
# visible, and a filter change rebuilds the grid. Nothing else on the page is
# touched, and the script does nothing when a grid has no `alt`.
GRID_LABEL_SCRIPT = """
<script>
(function () {
  var doc = window.parent.document;
  var frame = window.frameElement;
  if (frame) {
    // This helper carries no content of its own. Give it a title so it is not
    // an unnamed frame, and keep it out of the tab order and the a11y tree.
    frame.setAttribute("title", "Names the data grids");
    frame.setAttribute("aria-hidden", "true");
    frame.setAttribute("tabindex", "-1");
  }

  function nameGrid(region) {
    var name = region.getAttribute("aria-label");
    if (!name) return;
    var canvas = region.querySelector("canvas");
    if (canvas && canvas.getAttribute("aria-label") !== name) {
      canvas.setAttribute("aria-label", name);
    }
    var grid = region.querySelector('table[role="grid"]');
    if (grid && grid.getAttribute("aria-label") !== name) {
      grid.setAttribute("aria-label", name);
    }
  }

  function nameAll() {
    var regions = doc.querySelectorAll('[data-testid="stDataFrameResizable"]');
    for (var i = 0; i < regions.length; i++) {
      nameGrid(regions[i]);
    }
  }

  if (window.parent.__aqdGridNamer) {
    window.parent.__aqdGridNamer.disconnect();
  }
  // The comparisons inside nameGrid stop this from looping: a write only
  // happens when the value actually differs, so the observer settles.
  var observer = new MutationObserver(nameAll);
  observer.observe(doc.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["aria-label"]
  });
  window.parent.__aqdGridNamer = observer;
  nameAll();
})();
</script>
"""


def name_data_grids() -> None:
    """Give every dataframe canvas the name its grid already carries.

    The grids are named through ``alt`` (see :func:`responsive_table`), which
    names the surrounding region but leaves the canvas in the tab order
    unnamed. This runs once, after the tabs are built, and keeps the names on
    the canvases as grids mount and re-render.
    """
    components.html(GRID_LABEL_SCRIPT, height=0)


def rubric_weights_html() -> str:
    """The rubric weights as a table whose long question text wraps.

    st.dataframe is a canvas grid: it never wraps a cell and always scrolls
    sideways, which pushed the Question column off-screen on a phone. This
    plain HTML table wraps instead, and the media query turns each row into a
    stacked block under 640px, so the whole rubric stays readable without any
    horizontal scrolling. Wording and weights come straight from rubric.py.
    """
    rows = "".join(
        "<tr>"
        f'<td class="aqd-dim">{escape(dim.label)}</td>'
        f'<td class="aqd-weight">{dim.weight:.2f}</td>'
        f'<td class="aqd-question">{escape(dim.question)}</td>'
        "</tr>"
        for dim in DIMENSIONS
    )
    return (
        DASHBOARD_CSS
        + '<div class="aqd-rubric-wrap">'
        + '<table class="aqd-rubric" aria-label="Rubric dimensions, weights and questions">'
        + "<colgroup>"
        + '<col class="aqd-col-dim" />'
        + '<col class="aqd-col-weight" />'
        + '<col class="aqd-col-question" />'
        + "</colgroup>"
        + "<thead><tr>"
        + '<th scope="col">Dimension</th>'
        + '<th scope="col">Weight</th>'
        + '<th scope="col">Question</th>'
        + "</tr></thead><tbody>"
        + rows
        + "</tbody></table></div>"
    )


def card_value_text(value: object) -> str:
    """One cell as text, close to how the dataframe showed it."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.1f}" if value.is_integer() else f"{value:.2f}"
    return str(value)


def records_cards_html(
    frame: pd.DataFrame,
    *,
    aria_label: str,
    title_columns: Sequence[str] = (),
    subtitle_column: str | None = None,
    wide_columns: Sequence[str] = (),
) -> str:
    """The same rows as a list of labelled cards, for narrow viewports.

    Every column of every row appears here. The title columns and the subtitle
    move into the card heading, wide columns span the full width, and the list
    is a real <ul> of <li> cards so assistive technology announces the row count
    and each card as one item. CSS hides it above CARD_BREAKPOINT_PX, where the
    grid is shown instead.
    """
    fields = [
        column
        for column in frame.columns
        if column not in title_columns and column != subtitle_column
    ]
    cards = []
    for record in frame.to_dict("records"):
        title = " / ".join(card_value_text(record[column]) for column in title_columns)
        subtitle = card_value_text(record[subtitle_column]) if subtitle_column else ""
        head = ""
        if title or subtitle:
            head = (
                '<div class="aqd-card-head">'
                f'<span class="aqd-card-title">{escape(title)}</span>'
                f'<span class="aqd-card-sub">{escape(subtitle)}</span>'
                "</div>"
            )
        cells = []
        for column in fields:
            tag = f'<div class="{"aqd-wide" if column in wide_columns else ""}">'
            cells.append(
                f"{tag}<dt>{escape(str(column))}</dt>"
                f"<dd>{escape(card_value_text(record[column]))}</dd></div>"
            )
        cards.append(
            f'<li class="aqd-card">{head}<dl class="aqd-card-fields">{"".join(cells)}</dl></li>'
        )
    return (
        f'<ul class="aqd-cards" role="list" aria-label="{escape(aria_label, quote=True)}">'
        + "".join(cards)
        + "</ul>"
    )


def responsive_table(
    frame: pd.DataFrame,
    *,
    key: str,
    aria_label: str,
    title_columns: Sequence[str] = (),
    subtitle_column: str | None = None,
    wide_columns: Sequence[str] = (),
    height: int | None = None,
    column_config: dict | None = None,
) -> None:
    """One table in two presentations.

    Above CARD_BREAKPOINT_PX it is the dataframe grid, unchanged. At or below it
    the grid is hidden by CSS and the same frame is rendered as cards, so a
    phone or a tablet never has to swipe a grid sideways and no value is lost.
    """
    with st.container(key=f"{GRID_KEY_PREFIX}{key}"):
        # alt names the grid itself: without it every dataframe canvas is an
        # unnamed Tab stop and each grid's toolbar buttons ("Show/hide
        # columns", "Download as CSV") share one name across the page.
        options: dict = {"hide_index": True, "width": "stretch", "alt": aria_label}
        if height is not None:
            options["height"] = height
        if column_config is not None:
            options["column_config"] = column_config
        st.dataframe(frame, **options)
    st.markdown(
        records_cards_html(
            frame,
            aria_label=aria_label,
            title_columns=title_columns,
            subtitle_column=subtitle_column,
            wide_columns=wide_columns,
        ),
        unsafe_allow_html=True,
    )


def figure_html(path: Path, alt: str) -> str:
    """A report figure as an <img> that carries a description of what it shows.

    st.image renders an <img> with no alt attribute, which left the three report
    figures with nothing for a screen reader to announce. The PNG is inlined
    here instead so every figure gets real alt text, built from the same numbers
    the chart is drawn from.
    """
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<img class="aqd-figure" src="data:image/png;base64,{data}" '
        f'alt="{escape(alt, quote=True)}" />'
    )


def figure_block(path: Path, alt: str) -> None:
    """Draw a report figure if the pipeline has produced it."""
    if path.exists():
        st.markdown(figure_html(path, alt), unsafe_allow_html=True)


def _score_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "no score"
    return f"{float(value):.2f}"


def dimension_chart_description(summary: dict) -> str:
    """Describe the interactive mean-score-by-dimension chart from its numbers.

    vega-embed labels every chart "Vega visualization", which tells a screen
    reader nothing. A Vega-Lite description replaces that aria-label with a
    sentence built from the same numbers the bars are drawn from, so the chart
    is announced the way the static report figures already are.
    """
    models = summary["ranking"] or list(summary["models"])
    parts = []
    for dim in DIMENSIONS:
        scores = ", ".join(
            f"{model} {_score_text(summary['models'][model][f'mean_{dim.name}'])}"
            for model in models
        )
        parts.append(f"{dim.label}: {scores}")
    return (
        "Grouped horizontal bar chart of the mean score per rubric dimension for each "
        "model, bars on a 0 to 5 scale. " + "; ".join(parts) + "."
    )


def scores_by_model_alt(summary: dict) -> str:
    """Describe the scores-by-model chart from the numbers it plots."""
    models = summary["ranking"] or list(summary["models"])
    parts = []
    for dim in DIMENSIONS:
        scores = ", ".join(
            f"{model} {_score_text(summary['models'][model][f'mean_{dim.name}'])}" for model in models
        )
        parts.append(f"{dim.label}: {scores}")
    return (
        "Grouped bar chart of the mean rubric score for each model on each dimension, "
        "every bar on a 1 to 5 scale. " + "; ".join(parts) + "."
    )


def composite_distribution_alt(summary: dict) -> str:
    """Describe the composite distribution chart from the numbers it plots."""
    threshold = summary.get("pass_threshold", PASS_THRESHOLD)
    parts = []
    for model in summary["ranking"] or list(summary["models"]):
        scores = [
            row["composite"]
            for row in summary["rows"]
            if row["model"] == model and row["composite"] is not None
        ]
        if not scores:
            parts.append(f"{model}: no scored responses")
            continue
        at_or_above = sum(1 for value in scores if value >= threshold)
        parts.append(
            f"{model}: {len(scores)} scored responses, mean {sum(scores) / len(scores):.2f}, "
            f"lowest {min(scores):.2f}, highest {max(scores):.2f}, {at_or_above} at or above "
            f"the {threshold} pass threshold"
        )
    return (
        "Scatter plot of every response's weighted composite score on a 1 to 5 scale, one row "
        f"per model, with a dashed vertical line at the {threshold} pass threshold. "
        + "; ".join(parts)
        + "."
    )


def agreement_alt(summary: dict) -> str:
    """Describe the agreement chart from the numbers it plots."""
    parts = [
        f"{DIMENSION_LABELS[name]}: kappa {stats['kappa_quadratic']:.2f}, "
        f"{stats['within_one']:.0%} of pairs within one point, {stats['pairs']} pairs"
        for name, stats in summary["agreement"]["per_dimension"].items()
    ]
    return (
        "Horizontal bar chart of quadratic weighted kappa per dimension, where 1 is perfect "
        "agreement and 0 is chance. " + "; ".join(parts) + "."
    )


def comparison_frame(summary: dict) -> tuple[pd.DataFrame, list[str], int]:
    """Per-response comparison of the two arms, with no fixed arm names.

    The arms come from the data: the response ids in sorted order, each labelled
    with the model that produced it, so nothing here depends on them being "a"
    and "b" or on the models being called "Model A" and "Model B". A row where an
    arm has no valid composite is kept and marked NOT_COMPARABLE instead of being
    reported as a tie, and the count of those rows is returned with the frame.
    """
    rows = pd.DataFrame(summary["rows"])
    response_ids = sorted(rows["response_id"].unique())
    if len(response_ids) != 2:
        raise ValueError(
            f"found {len(response_ids)} response ids: {', '.join(response_ids) or 'none'}"
        )
    labels = []
    for response_id in response_ids:
        models = sorted(rows.loc[rows["response_id"] == response_id, "model"].unique())
        if len(models) != 1:
            raise ValueError(f"response id {response_id!r} maps to {len(models)} models")
        labels.append(models[0])

    # One row per item. dropna=False on pivot_table would build the full cross
    # product of item_id and task_type (20 items x 5 task types = 100 rows), so
    # the scored values are joined back onto the item list instead: an item that
    # neither arm scored still gets a row, and no item is invented.
    table = rows.pivot_table(
        index=["item_id", "task_type"],
        columns="response_id",
        values="composite",
    )
    table = table.reindex(columns=response_ids)
    items = rows[["item_id", "task_type"]].drop_duplicates()
    table = items.set_index(["item_id", "task_type"]).join(table).reset_index()
    table.columns = ["Item", "Task type", *labels]
    left, right = labels
    table["Difference"] = (table[left] - table[right]).round(2)
    better = []
    for left_score, right_score in zip(table[left], table[right]):
        if pd.isna(left_score) or pd.isna(right_score):
            better.append(NOT_COMPARABLE)
        elif abs(left_score - right_score) <= TIE_TOLERANCE:
            better.append("Tie")
        else:
            better.append(left if left_score > right_score else right)
    table["Better"] = better
    return table, labels, sum(1 for value in better if value == NOT_COMPARABLE)


def adjudication_note(entry: dict, item: dict) -> str:
    """A short, honest note: what the split is, not a manufactured answer."""
    dimensions = ", ".join(DIMENSION_LABELS[name].lower() for name in entry["dimensions_in_conflict"])
    gap = entry["max_gap"]
    text = (
        f"The two annotators are {gap} points apart on {dimensions}. That is wide enough that "
        "averaging would hide the problem, so the row is provisional. "
    )
    if "accuracy" in entry["dimensions_in_conflict"]:
        text += (
            "My first move would be to check the specific claim against the source rather than "
            "re-reading the whole response: accuracy splits usually come down to one sentence, "
            "and if the rubric does not say whether a single false aside is a 2 or a 3, the "
            "anchor needs rewriting before the next batch."
        )
    else:
        text += (
            "Format and tone splits usually mean the constraint was ambiguous, so I would tighten "
            "the prompt or the anchor, then re-score the row and record the decision in the log."
        )
    return text


if __name__ == "__main__":
    main()
