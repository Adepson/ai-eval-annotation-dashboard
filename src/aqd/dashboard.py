"""Streamlit dashboard for the evaluation run.

    streamlit run src/aqd/dashboard.py

It reads reports/summary.json, which scripts/run_pipeline.py writes, and the
project files under data/. Nothing is recomputed here, so the dashboard can
never disagree with the report.
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aqd.rubric import DIMENSIONS, PASS_THRESHOLD  # noqa: E402

SUMMARY_PATH = ROOT / "reports" / "summary.json"
ITEMS_PATH = ROOT / "data" / "demo_items.jsonl"
FIGURES = ROOT / "reports" / "figures"

DIMENSION_LABELS = {dim.name: dim.label for dim in DIMENSIONS}
MODEL_COLOURS = {"Model A": "#2f6f8f", "Model B": "#d08b3e"}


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

        figure = FIGURES / "scores_by_model.png"
        if figure.exists():
            st.image(str(figure), width="stretch")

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
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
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

        figure = FIGURES / "composite_distribution.png"
        if figure.exists():
            st.image(str(figure), width="stretch")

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
            .properties(height=300),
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
        )

        st.markdown("**Does the ranking depend on one annotator?**")
        sensitivity = pd.DataFrame(summary["annotator_sensitivity"]).T
        st.dataframe(sensitivity.round(2), width="stretch")
        st.caption(
            "Each row recomputes the model means using only that annotator's scores. "
            "If the ranking flips, the conclusion rests on one person's judgement."
        )

        st.markdown("**Per response**")
        comparison = rows.pivot_table(
            index=["item_id", "task_type"], columns="response_id", values="composite"
        ).reset_index()
        comparison.columns = ["Item", "Task type", "Model A", "Model B"]
        comparison["Difference"] = (comparison["Model A"] - comparison["Model B"]).round(2)
        comparison["Better"] = comparison["Difference"].apply(
            lambda value: "Model A"
            if value > 0.05
            else ("Model B" if value < -0.05 else "Tie")
        )
        st.dataframe(
            comparison.round(2), hide_index=True, width="stretch", height=420
        )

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
        st.table(
            checks.style.set_properties(**{"white-space": "pre-wrap", "text-align": "left"})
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
        st.dataframe(coverage, hide_index=True, width="stretch")

        st.subheader("Agreement")
        figure = FIGURES / "agreement_by_dimension.png"
        if figure.exists():
            st.image(str(figure), width="stretch")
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
        st.dataframe(agreement_table, hide_index=True, width="stretch")

        st.info(
            "Zero-padded or out-of-range scores are excluded field by field, duplicates are "
            "collapsed to the first submission, and rows pointing at unknown items are dropped "
            "before anything is scored. Every one of those decisions is listed above."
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
            score_table = pd.DataFrame(entry["scores"]).T
            score_table = score_table.rename(columns=DIMENSION_LABELS)
            st.dataframe(score_table, width="stretch")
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
        with st.container(key="aqd-scored-grid"):
            st.dataframe(filtered, hide_index=True, width="stretch", height=520)
        st.markdown(scored_responses_cards_html(filtered), unsafe_allow_html=True)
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
/* The scored-responses grid on the Data tab is a canvas dataframe: it cannot
   wrap a cell, so on a phone its eleven columns sit outside the viewport and
   the grid needs a sideways swipe. Above 640px the grid is untouched. Under
   640px it is hidden and the same rows are rendered as labelled cards, so
   every field of every row is readable without any horizontal scrolling.
   No data is dropped: the cards are built from the same filtered frame the
   dataframe and the CSV download use. */
.aqd-scored-cards { display: none; }
@media (max-width: 640px) {
  .st-key-aqd-scored-grid { display: none; }
  .aqd-scored-cards { display: block; }
  .aqd-scored-card {
    box-sizing: border-box;
    border: 1px solid rgba(49, 51, 63, 0.2);
    border-radius: 0.5rem;
    padding: 0.6rem 0.75rem;
    margin: 0 0 0.6rem;
  }
  .aqd-scored-card:last-child { margin-bottom: 0; }
  .aqd-scored-head {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.35rem;
    margin-bottom: 0.45rem;
  }
  .aqd-scored-title { font-weight: 600; }
  .aqd-scored-model { font-size: 0.8rem; opacity: 0.75; }
  .aqd-scored-fields {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 0.3rem 0.6rem;
    margin: 0;
  }
  .aqd-scored-fields > div { min-width: 0; }
  .aqd-scored-fields dt {
    font-size: 0.72rem;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    opacity: 0.6;
    margin: 0;
  }
  .aqd-scored-fields dd {
    margin: 0;
    font-size: 0.9rem;
    overflow-wrap: break-word;
  }
  .aqd-scored-fields > div.aqd-wide { grid-column: 1 / -1; }
}
</style>
"""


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


SCORED_CARD_FIELDS = (
    ("Task", "Task"),
    ("Model", "Model"),
    ("Accuracy", "Accuracy"),
    ("Relevance", "Relevance"),
    ("Instruction following", "Instruction following"),
    ("Composite", "Composite"),
    ("Grade", "Grade"),
    ("Annotators (complete)", "Annotators (complete)"),
    ("Provisional", "Provisional"),
)


def scored_value_text(value: object) -> str:
    """One cell as text, close to how the dataframe showed it."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.1f}" if value.is_integer() else f"{value:.2f}"
    return str(value)


def scored_responses_cards_html(display: pd.DataFrame) -> str:
    """The scored-responses rows as labelled cards, shown only under 640px.

    The grid itself stays for wide screens, where all eleven columns fit. A
    canvas dataframe cannot wrap a cell, so on a phone the rightmost columns
    sat outside the viewport; these cards carry every field of every row from
    the same filtered frame the grid and the CSV download use, so nothing is
    hidden and the filter and download keep working unchanged.
    """
    cards = []
    for record in display.to_dict("records"):
        fields = "".join(
            f"<div><dt>{escape(label)}</dt><dd>{escape(scored_value_text(record[column]))}</dd></div>"
            for column, label in SCORED_CARD_FIELDS
        )
        title = f"{record['Item']} / {record['Response']}"
        cards.append(
            '<article class="aqd-scored-card">'
            '<div class="aqd-scored-head">'
            f'<span class="aqd-scored-title">{escape(str(title))}</span>'
            f'<span class="aqd-scored-model">{escape(str(record["Model"]))}</span>'
            "</div>"
            f'<dl class="aqd-scored-fields">{fields}</dl>'
            "</article>"
        )
    return (
        '<div class="aqd-scored-cards" role="list" aria-label="Scored responses as cards">'
        + "".join(cards)
        + "</div>"
    )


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
