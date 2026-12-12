"""Render the artifacts: a JSON summary, a markdown report and three figures.

Everything the dashboard reads is produced here, so the numbers in the README,
the markdown report and the dashboard all come from one run of the pipeline.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

from .rubric import DIMENSIONS, PASS_THRESHOLD, rubric_summary  # noqa: E402

INK = "#1f2933"
MUTED = "#7b8794"
MODEL_COLOURS = ("#2f6f8f", "#d08b3e")
REPO_ROOT = Path(__file__).resolve().parents[2]


INPUT_DIRS = ("data", "src")


def source_fingerprint(paths: Sequence[str] = INPUT_DIRS) -> str:
    """A short SHA-256 over the files the pipeline actually reads.

    The stamp has to be a function of the inputs alone. A commit timestamp is not:
    the commit that carries a regenerated report is itself a commit that changed
    ``src/``, so the value baked into the file can never match the value the next
    run computes, and the tree stays dirty forever. Hashing the inputs closes that
    loop. Renaming or editing a file changes the fingerprint; running the pipeline
    twice on the same checkout does not.
    """
    digest = hashlib.sha256()
    for name in paths:
        root = REPO_ROOT / name
        if not root.is_dir():
            continue
        files = sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".pyo"}
        )
        for path in files:
            digest.update(path.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()[:12]


def generated_at() -> str | None:
    """An optional human date, recorded only when the caller pins one.

    A wall-clock stamp would dirty the working tree on every run, so the artifacts
    are identified by ``source_fingerprint`` instead. ``SOURCE_DATE_EPOCH`` still
    works when a real date is wanted (a release, for instance); otherwise this
    returns None and the report says the fingerprint is the stamp.
    """
    epoch = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    if not epoch:
        return None
    try:
        stamp = datetime.fromtimestamp(int(epoch), tz=timezone.utc)
    except (TypeError, ValueError):
        return None
    return stamp.strftime("%Y-%m-%d %H:%M UTC")


def _style_axes(axis) -> None:
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color("#cbd2d9")
    axis.tick_params(colors=MUTED, labelsize=9)
    axis.grid(axis="y", color="#e4e7eb", linewidth=0.8)
    axis.set_axisbelow(True)


def plot_scores_by_model(evaluation: dict, out_path: Path) -> None:
    models = evaluation["ranking"] or list(evaluation["models"])
    dimensions = [dim.label for dim in DIMENSIONS]
    width = 0.36

    figure, axis = plt.subplots(figsize=(7.2, 3.9))
    for offset, (model, colour) in enumerate(zip(models, MODEL_COLOURS)):
        values = [evaluation["models"][model][f"mean_{dim.name}"] or 0 for dim in DIMENSIONS]
        positions = [index + (offset - 0.5) * width for index in range(len(dimensions))]
        bars = axis.bar(positions, values, width=width, label=model, color=colour, edgecolor="white")
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8, color=INK)

    axis.set_xticks(range(len(dimensions)))
    axis.set_xticklabels(dimensions)
    axis.set_ylim(0, 5.6)
    axis.set_ylabel("Mean score (1-5)", color=INK, fontsize=9)
    axis.set_title("Rubric scores by dimension", color=INK, fontsize=11, loc="left")
    axis.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    _style_axes(axis)
    figure.tight_layout()
    figure.savefig(out_path, dpi=160)
    plt.close(figure)


def plot_composite_distribution(evaluation: dict, out_path: Path) -> None:
    models = evaluation["ranking"] or list(evaluation["models"])
    figure, axis = plt.subplots(figsize=(7.2, 3.4))

    for index, (model, colour) in enumerate(zip(models, MODEL_COLOURS)):
        values = [
            row["composite"]
            for row in evaluation["rows"]
            if row["model"] == model and row["composite"] is not None
        ]
        jitter = [((i % 5) - 2) * 0.045 for i in range(len(values))]
        axis.scatter(
            values,
            [index + offset for offset in jitter],
            s=46,
            color=colour,
            alpha=0.75,
            edgecolor="white",
            linewidth=0.6,
            label=model,
        )

    axis.axvline(PASS_THRESHOLD, color="#b44d4d", linestyle="--", linewidth=1)
    axis.text(
        PASS_THRESHOLD + 0.06,
        1.0,
        f"pass threshold {PASS_THRESHOLD}",
        transform=axis.get_xaxis_transform(),
        va="bottom",
        ha="left",
        fontsize=8,
        color="#b44d4d",
    )
    axis.set_ylim(-0.6, len(models) - 0.15)
    axis.set_yticks(range(len(models)))
    axis.set_yticklabels(models)
    axis.set_xlim(1, 5)
    axis.set_xlabel("Weighted composite score (1-5)", color=INK, fontsize=9)
    axis.set_title("Distribution of composite scores per response", color=INK, fontsize=11, loc="left")
    axis.grid(axis="x", color="#e4e7eb", linewidth=0.8)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=9)
    figure.tight_layout()
    figure.savefig(out_path, dpi=160)
    plt.close(figure)


def plot_agreement(quality: dict, out_path: Path) -> None:
    per_dimension = quality["agreement"]["per_dimension"]
    labels = [dim.label for dim in DIMENSIONS]
    kappas = [per_dimension[dim.name]["kappa_quadratic"] for dim in DIMENSIONS]
    within_one = [per_dimension[dim.name]["within_one"] for dim in DIMENSIONS]

    figure, axis = plt.subplots(figsize=(7.2, 3.4))
    bars = axis.barh(labels, kappas, color="#4c8a6f", height=0.5, edgecolor="white")
    axis.bar_label(bars, labels=[f"kappa {value:.2f}" for value in kappas], padding=4, fontsize=8, color=INK)
    for index, value in enumerate(within_one):
        axis.annotate(
            f"{value:.0%} within 1 point",
            xy=(0.04, index),
            xycoords="data",
            va="center",
            ha="left",
            fontsize=8,
            color="white",
        )
    axis.axvline(0, color="#cbd2d9", linewidth=1)
    axis.set_xlim(-0.1, 1.0)
    axis.set_xlabel("Quadratic weighted Cohen's kappa", color=INK, fontsize=9)
    axis.set_title("Inter-rater agreement by dimension", color=INK, fontsize=11, loc="left")
    axis.grid(axis="x", color="#e4e7eb", linewidth=0.8)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=9)
    figure.tight_layout()
    figure.savefig(out_path, dpi=160)
    plt.close(figure)


def _fmt(value, digits: int = 2) -> str:
    """Format an optional number for a markdown table cell."""
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:  # NaN
        return "n/a"
    return f"{number:.{digits}f}"


def _markdown_report(dataset: dict, quality: dict, evaluation: dict, meta: dict) -> str:
    models = evaluation["ranking"] or list(evaluation["models"])
    agreement = quality["agreement"]
    lines: list[str] = []

    lines.append("# Evaluation and annotation quality report")
    lines.append("")
    stamp = meta.get("generated_at")
    lead = f"Generated {stamp} " if stamp else "Generated "
    lines.append(
        f"{lead}from inputs fingerprint `{meta['source_fingerprint']}` by `scripts/run_pipeline.py`. "
        "That fingerprint is a SHA-256 over `data/` and `src/`, not a clock reading, so re-running "
        "the pipeline on a fresh clone reproduces this file byte for byte and leaves the working "
        "tree clean. Set `SOURCE_DATE_EPOCH` if you want a date recorded alongside it."
    )
    lines.append("")
    lines.append(
        "All data in this repository is a small demo set built for this project: example "
        "prompts, example responses and example annotations. It is a demonstration of the "
        "workflow rather than a benchmark result."
    )
    lines.append("")

    lines.append("## 1. Dataset")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Items (prompts) | {dataset['items']} |")
    lines.append(f"| Model responses | {dataset['responses']} |")
    lines.append(f"| Annotators | {', '.join(dataset['annotators'])} |")
    lines.append(f"| Expected annotation rows | {dataset['expected_rows']} |")
    lines.append(f"| Rows received | {dataset['rows_received']} |")
    lines.append(f"| Rows used after cleaning | {dataset['rows_used']} |")
    lines.append(f"| Completeness | {dataset['completeness']:.1%} |")
    lines.append("")

    lines.append("## 2. Quality checks")
    lines.append("")
    lines.append("| Check | Status | Detail |")
    lines.append("| --- | --- | --- |")
    for check in quality["checks"]:
        status = "FAIL" if check["severity"] == "fail" else "pass"
        lines.append(f"| `{check['check']}` | {status} | {check['message']} |")
    lines.append("")

    failed = [check for check in quality["checks"] if check["severity"] == "fail"]
    if failed:
        lines.append("### Rows that need attention")
        lines.append("")
        for check in failed:
            lines.append(f"**{check['check']}**")
            lines.append("")
            if check["check"] == "invalid_values":
                lines.append("| Item | Response | Annotator | Dimension | Value | Problem |")
                lines.append("| --- | --- | --- | --- | --- | --- |")
                for row in check["rows"][:10]:
                    lines.append(
                        f"| {row['item_id']} | {row['response_id']} | {row['annotator_id']} | "
                        f"{row['dimension']} | `{row['value']}` | {row['problem']} |"
                    )
            elif check["check"] in {"duplicate_rows", "conflicting_duplicates"}:
                lines.append("| Item | Response | Annotator | Copies |")
                lines.append("| --- | --- | --- | --- |")
                for row in check["rows"]:
                    lines.append(
                        f"| {row['item_id']} | {row['response_id']} | {row['annotator_id']} | "
                        f"{row['occurrences']} |"
                    )
            else:
                lines.append("| Item | Response | Annotator |")
                lines.append("| --- | --- | --- |")
                for row in check["rows"]:
                    lines.append(
                        f"| {row.get('item_id', '')} | {row.get('response_id', '')} | "
                        f"{row.get('annotator_id', '')} |"
                    )
            lines.append("")

    lines.append("## 3. Inter-rater agreement")
    lines.append("")
    lines.append("| Dimension | Pairs | Exact agreement | Within 1 point | Mean abs. difference | Quadratic kappa |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for dim in DIMENSIONS:
        stats = agreement["per_dimension"][dim.name]
        lines.append(
            f"| {dim.label} | {stats['pairs']} | {stats['exact_agreement']:.1%} | "
            f"{stats['within_one']:.1%} | {stats['mean_abs_diff']:.2f} | {stats['kappa_quadratic']:.2f} |"
        )
    lines.append("")
    lines.append(
        f"Mean kappa across dimensions: **{agreement['mean_kappa']:.2f}**. "
        f"Overall exact agreement {agreement['overall_exact_agreement']:.1%}, "
        f"within one point {agreement['overall_within_one']:.1%}."
    )
    lines.append("")
    lines.append(
        "Kappa is quadratic weighted, so a 5 vs 2 disagreement costs much more than 5 vs 4. "
        "Anything below roughly 0.6 on a five-point scale means the rubric wording, not the "
        "annotator, needs another pass."
    )
    lines.append("")
    lines.append(
        f"Pairs are complete two-annotator pairs, counted per dimension. The {dataset['responses']} "
        "responses lose a pair when an annotator never submitted that row and when a submitted "
        "score for that dimension is blank or out of range, which is why the pair count is lower "
        "than the number of responses. A conflicting duplicate does not remove a pair: the first "
        "copy is kept for scoring and the key is flagged in section 2."
    )
    lines.append("")

    lines.append("## 4. Adjudication queue")
    lines.append("")
    lines.append(
        f"{quality['adjudication']['count']} responses differ by at least "
        f"{quality['adjudication']['gap_threshold']} points on at least one dimension. "
        "These rows are marked provisional rather than silently averaged."
    )
    lines.append("")
    if quality["adjudication"]["items"]:
        lines.append("| Item | Model | Task | Conflicting dimensions | Max gap |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in quality["adjudication"]["items"]:
            lines.append(
                f"| {row['item_id']} ({row['response_id']}) | {row['model']} | {row['task_type']} | "
                f"{', '.join(row['dimensions_in_conflict'])} | {row['max_gap']} |"
            )
        lines.append("")

    lines.append("## 5. Model comparison")
    lines.append("")
    lines.append("| Model | Responses | Mean composite | Accuracy | Relevance | Instruction following | Pass rate |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for model in models:
        stats = evaluation["models"][model]
        lines.append(
            f"| {model} | {stats['scored']} | {stats['mean_composite']:.2f} | "
            f"{stats['mean_accuracy']:.2f} | {stats['mean_relevance']:.2f} | "
            f"{stats['mean_instruction_following']:.2f} | {stats['pass_rate']:.0%} |"
        )
    lines.append("")

    head = evaluation["head_to_head"]
    model_a, model_b = head["models"]
    lines.append(
        f"Head to head across {head['items_compared']} items: {model_a} wins "
        f"{head['model_a_wins']}, {model_b} wins {head['model_b_wins']}, ties {head['ties']}."
    )
    if head.get("items_not_compared"):
        lines.append("")
        lines.append(
            f"{head['items_not_compared']} item(s) are left out of that count because one arm has "
            "no valid composite score; a missing score is not a tie."
        )
    lines.append("")
    lines.append("### By task type")
    lines.append("")
    lines.append("| Task type | Responses | " + " | ".join(models) + " |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in models) + " |")
    for task_type, stats in evaluation["by_task_type"].items():
        cells = " | ".join(_fmt(stats["mean_by_model"].get(model)) for model in models)
        lines.append(f"| {task_type} | {stats['n']} | {cells} |")
    lines.append("")

    sensitivity = evaluation["annotator_sensitivity"]
    if sensitivity:
        lines.append("### Does the ranking depend on one annotator?")
        lines.append("")
        lines.append("| Annotator | " + " | ".join(models) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in models) + " |")
        for annotator_id, per_model in sorted(sensitivity.items()):
            cells = " | ".join(_fmt(per_model.get(model)) for model in models)
            lines.append(f"| {annotator_id} | {cells} |")
        lines.append("")
        rankings = [
            sorted(
                per_model,
                key=lambda model: per_model[model] if per_model[model] is not None else -1.0,
                reverse=True,
            )
            for per_model in sensitivity.values()
        ]
        stable = len({tuple(ranking) for ranking in rankings}) == 1
        lines.append(
            "The winner is the same for every annotator in isolation."
            if stable
            else "The winner changes when only one annotator is used, so the conclusion is not robust."
        )
        lines.append("")

    lines.append("## 6. Rubric")
    lines.append("")
    lines.append(rubric_summary())
    lines.append("")
    lines.append("## 7. Method notes and limits")
    lines.append("")
    lines.append(
        "- Scores are averaged across annotators only where a value exists; a missing row is not "
        "imputed and not treated as zero."
    )
    lines.append(
        "- Duplicate rows collapse to the first submission before scoring, identical copies and "
        "conflicting copies alike. Every duplicate is still listed in section 2, and a conflicting "
        "duplicate keeps its first copy but is flagged there for review rather than trusted silently."
    )
    cases = quality["adjudication"]["count"]
    lines.append(
        "- With two annotators and a single pass, kappa is a diagnostic of the rubric, not a "
        f"measurement of annotator skill. {cases} adjudication "
        f"{'case' if cases == 1 else 'cases'} out of this sample "
        f"{'is' if cases == 1 else 'are'} a prompt to rewrite anchors, not to grade people."
    )
    lines.append(
        "- The sample is deliberately small. Treat every number here as a demonstration of "
        "the workflow rather than a benchmark result."
    )
    lines.append("")
    return "\n".join(lines)


def build_artifacts(
    items: Sequence[dict],
    quality: dict,
    evaluation: dict,
    out_dir: str | Path,
    figures_dir: str | Path,
) -> dict:
    out_dir = Path(out_dir)
    figures_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    public_quality = {key: value for key, value in quality.items() if not key.startswith("_")}
    meta = {
        "source_fingerprint": source_fingerprint(),
        "generated_at": generated_at(),
        "items": len(items),
        "rubric_weights": {dim.name: dim.weight for dim in DIMENSIONS},
        "pass_threshold": PASS_THRESHOLD,
    }

    summary = {
        "meta": meta,
        "dataset": public_quality["dataset"],
        "per_annotator": public_quality["per_annotator"],
        "checks": public_quality["checks"],
        "failed_checks": public_quality["failed_checks"],
        "agreement": public_quality["agreement"],
        "adjudication": public_quality["adjudication"],
        "models": evaluation["models"],
        "ranking": evaluation["ranking"],
        "head_to_head": {k: v for k, v in evaluation["head_to_head"].items() if k != "detail"},
        "by_task_type": evaluation["by_task_type"],
        "annotator_sensitivity": evaluation["annotator_sensitivity"],
        "rows": evaluation["rows"],
    }

    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_path = out_dir / "quality_report.md"
    report_path.write_text(
        _markdown_report(public_quality["dataset"], public_quality, evaluation, meta), encoding="utf-8"
    )

    plot_scores_by_model(evaluation, figures_dir / "scores_by_model.png")
    plot_composite_distribution(evaluation, figures_dir / "composite_distribution.png")
    plot_agreement(public_quality, figures_dir / "agreement_by_dimension.png")

    return {
        "summary": json_path,
        "report": report_path,
        "figures": [
            figures_dir / "scores_by_model.png",
            figures_dir / "composite_distribution.png",
            figures_dir / "agreement_by_dimension.png",
        ],
    }
