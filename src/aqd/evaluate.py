"""Score the responses against the rubric and compare the two models.

Scores are averaged across annotators after the quality checks have run, so a
missing row or a blank field does not quietly become a zero. Every averaged row
records how many annotators contributed and whether the row is provisional
(the annotators disagreed enough that a human should adjudicate it).
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Sequence

from .quality import Annotation
from .rubric import (
    DIMENSION_NAMES,
    PASS_THRESHOLD,
    composite,
    grade,
    passes,
)

TIE_TOLERANCE = 0.05


def _row_scores(annotations: Sequence[Annotation]) -> dict[tuple[str, str], dict[str, float]]:
    """Per (item, response), average each dimension over the annotators who scored it."""
    buckets: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for annotation in annotations:
        for dim in DIMENSION_NAMES:
            score = annotation.scores.get(dim)
            if score is not None:
                buckets[annotation.item_key][dim].append(float(score))

    rows: dict[tuple[str, str], dict[str, float]] = {}
    for key, per_dim in buckets.items():
        rows[key] = {dim: round(mean(values), 4) for dim, values in per_dim.items() if values}
    return rows


def score_responses(
    items: Sequence[dict], annotations: Sequence[Annotation], provisional: set[tuple[str, str]] | None = None
) -> list[dict]:
    provisional = provisional or set()
    averaged = _row_scores(annotations)
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for annotation in annotations:
        if all(annotation.scores.get(dim) is not None for dim in DIMENSION_NAMES):
            counts[annotation.item_key] += 1

    rows: list[dict] = []
    for item in items:
        for response in item["responses"]:
            key = (item["item_id"], response["response_id"])
            scores = averaged.get(key, {})
            if len(scores) < len(DIMENSION_NAMES):
                # Not enough evidence to score this response at all.
                rows.append(
                    {
                        "item_id": item["item_id"],
                        "response_id": response["response_id"],
                        "model": response["model"],
                        "task_type": item["task_type"],
                        "annotators": counts.get(key, 0),
                        "composite": None,
                        "grade": "Unscored",
                        "passed": None,
                        "provisional": key in provisional,
                        **{dim: None for dim in DIMENSION_NAMES},
                    }
                )
                continue
            value = composite(scores)
            rows.append(
                {
                    "item_id": item["item_id"],
                    "response_id": response["response_id"],
                    "model": response["model"],
                    "task_type": item["task_type"],
                    "annotators": counts.get(key, 0),
                    "composite": value,
                    "grade": grade(value),
                    "passed": passes(value),
                    "provisional": key in provisional,
                    **{dim: scores.get(dim) for dim in DIMENSION_NAMES},
                }
            )
    return rows


def model_summary(rows: Sequence[dict]) -> dict:
    summary: dict[str, dict] = {}
    by_model: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    for model, model_rows in by_model.items():
        scored = [row for row in model_rows if row["composite"] is not None]
        summary[model] = {
            "responses": len(model_rows),
            "scored": len(scored),
            "mean_composite": round(mean(row["composite"] for row in scored), 4) if scored else None,
            **{
                f"mean_{dim}": round(mean(row[dim] for row in scored), 4) if scored else None
                for dim in DIMENSION_NAMES
            },
            "pass_rate": round(sum(1 for row in scored if row["passed"]) / len(scored), 4) if scored else None,
            "grade_distribution": _distribution(scored),
            "provisional": sum(1 for row in scored if row["provisional"]),
        }
    return summary


def _distribution(rows: Sequence[dict]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["grade"]] += 1
    return dict(sorted(counts.items()))


def _arm_labels(rows: Sequence[dict], response_ids: Sequence[str]) -> dict[str, str]:
    """Map each response id to the model that wrote it, without assuming names."""
    labels = {}
    for response_id in response_ids:
        models = sorted({row["model"] for row in rows if row["response_id"] == response_id})
        if len(models) != 1:
            raise ValueError(
                f"response id {response_id!r} maps to {len(models)} models "
                f"({', '.join(models) or 'none'}); each arm needs exactly one model"
            )
        labels[response_id] = models[0]
    return labels


def head_to_head(rows: Sequence[dict]) -> dict:
    """Per item, which arm scored higher under the rubric.

    The two arms are the two response ids present in the data, in sorted order,
    so nothing here depends on them being called "a" and "b". A row where one
    arm has no valid composite cannot be compared: it is counted in
    ``items_not_compared`` instead of being recorded as a tie, because a missing
    score is not evidence that the two responses scored the same.
    """
    response_ids = sorted({row["response_id"] for row in rows})
    if len(response_ids) != 2:
        raise ValueError(
            "head_to_head compares exactly two response ids; found "
            f"{len(response_ids)}: {', '.join(response_ids) or 'none'}"
        )
    labels = _arm_labels(rows, response_ids)
    left_id, right_id = response_ids

    by_item: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        if row["composite"] is not None:
            by_item[row["item_id"]][row["response_id"]] = row

    wins = {"left": 0, "right": 0, "tie": 0}
    detail = []
    not_compared = 0
    for item_id in sorted({row["item_id"] for row in rows}):
        responses = by_item.get(item_id, {})
        if left_id not in responses or right_id not in responses:
            not_compared += 1
            continue
        left, right = responses[left_id]["composite"], responses[right_id]["composite"]
        diff = left - right
        if abs(diff) <= TIE_TOLERANCE:
            outcome = "tie"
        elif diff > 0:
            outcome = "left"
        else:
            outcome = "right"
        wins[outcome] += 1
        detail.append(
            {
                "item_id": item_id,
                "model_a": left,
                "model_b": right,
                "difference": round(diff, 4),
                "winner": outcome,
            }
        )

    # model_a/model_b_wins are kept for the report and the dashboard: they are
    # the first and second arm in models/response_ids order, not fixed names.
    return {
        "models": [labels[left_id], labels[right_id]],
        "response_ids": [left_id, right_id],
        "items_compared": len(detail),
        "items_not_compared": not_compared,
        "model_a_wins": wins["left"],
        "model_b_wins": wins["right"],
        "ties": wins["tie"],
        "detail": detail,
    }


def by_task_type(rows: Sequence[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row["composite"] is not None:
            grouped[row["task_type"]].append(row)

    out = {}
    for task_type, task_rows in sorted(grouped.items()):
        per_model: dict[str, float] = {}
        for model in sorted({row["model"] for row in task_rows}):
            values = [row["composite"] for row in task_rows if row["model"] == model]
            if values:
                per_model[model] = round(mean(values), 4)
        out[task_type] = {"n": len(task_rows), "mean_by_model": per_model}
    return out


def annotator_sensitivity(
    items: Sequence[dict], annotations: Sequence[Annotation], annotator_ids: Sequence[str]
) -> dict:
    """Does the model ranking survive if only one annotator is used?

    Averaging two annotators can hide a weak rubric or a single careless rater.
    Recomputing the means per annotator shows whether the conclusion depends on
    who did the rating.
    """
    out = {}
    for annotator_id in annotator_ids:
        subset = [a for a in annotations if a.annotator_id == annotator_id]
        rows = score_responses(items, subset)
        summary = model_summary(rows)
        out[annotator_id] = {
            model: stats["mean_composite"] for model, stats in summary.items()
        }
    return out


def build_evaluation(
    items: Sequence[dict],
    annotations: Sequence[Annotation],
    adjudication: Sequence[dict],
    annotator_ids: Sequence[str],
) -> dict:
    provisional = {(row["item_id"], row["response_id"]) for row in adjudication}
    rows = score_responses(items, annotations, provisional)
    summary = model_summary(rows)
    ranked = sorted(
        (model for model in summary if summary[model]["mean_composite"] is not None),
        key=lambda model: summary[model]["mean_composite"],
        reverse=True,
    )
    return {
        "rows": rows,
        "models": summary,
        "ranking": ranked,
        "head_to_head": head_to_head(rows),
        "by_task_type": by_task_type(rows),
        "annotator_sensitivity": annotator_sensitivity(items, annotations, annotator_ids),
        "pass_threshold": PASS_THRESHOLD,
    }
