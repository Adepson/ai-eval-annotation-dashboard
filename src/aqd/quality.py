"""Annotation quality checks.

Three families of check:

* structural - missing rows, duplicate rows, out-of-range values, records that
  point at items which do not exist;
* agreement - how often two annotators agree on the same response, and a
  quadratic weighted kappa that corrects for chance agreement;
* triage - the rows where the two annotators are far apart, collected into an
  adjudication queue instead of being silently averaged.

The functions here take plain lists of dicts so they are easy to test and easy
to reuse on a different annotation export.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .rubric import ADJUDICATION_GAP, DIMENSION_NAMES, SCORE_MAX, SCORE_MIN

ITEM_KEY = ("item_id", "response_id")
ROW_KEY = ("item_id", "response_id", "annotator_id")


@dataclass
class Issue:
    check: str
    severity: str  # "fail" or "warn"
    message: str
    rows: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "check": self.check,
            "severity": self.severity,
            "message": self.message,
            "count": len(self.rows),
            "rows": self.rows,
        }


@dataclass
class Annotation:
    item_id: str
    response_id: str
    annotator_id: str
    scores: dict[str, float | None]
    confidence: int | None = None
    submitted_at: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.item_id, self.response_id, self.annotator_id)

    @property
    def item_key(self) -> tuple[str, str]:
        return (self.item_id, self.response_id)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #


def load_items(path: str | Path) -> list[dict]:
    items = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def item_index(items: Sequence[dict]) -> dict[tuple[str, str], dict]:
    """Map (item_id, response_id) to response metadata."""
    index: dict[tuple[str, str], dict] = {}
    for item in items:
        for response in item["responses"]:
            index[(item["item_id"], response["response_id"])] = {
                "model": response["model"],
                "task_type": item["task_type"],
                "prompt": item["prompt"],
                "text": response["text"],
                "key_fact": item.get("key_fact", ""),
            }
    return index


def _to_score(value: object) -> tuple[float | None, str | None]:
    """Return (score, error). Blank or unparseable values become None."""
    if value is None:
        return None, "blank"
    if isinstance(value, str) and not value.strip():
        return None, "blank"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, "not_a_number"
    if number != int(number):
        return None, "not_an_integer"
    if number < SCORE_MIN or number > SCORE_MAX:
        return None, "out_of_range"
    return int(number), None


def load_annotations(paths: Iterable[str | Path]) -> list[Annotation]:
    annotations: list[Annotation] = []
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                scores: dict[str, float | None] = {}
                for dim in DIMENSION_NAMES:
                    score, _error = _to_score(raw.get(dim))
                    scores[dim] = score
                confidence = raw.get("confidence")
                annotations.append(
                    Annotation(
                        item_id=(raw.get("item_id") or "").strip(),
                        response_id=(raw.get("response_id") or "").strip(),
                        annotator_id=(raw.get("annotator_id") or "").strip(),
                        scores=scores,
                        confidence=int(confidence) if confidence not in (None, "") else None,
                        submitted_at=raw.get("submitted_at") or None,
                    )
                )
    return annotations


# --------------------------------------------------------------------------- #
# structural checks
# --------------------------------------------------------------------------- #


def _count(number: int, singular: str, plural: str | None = None) -> str:
    """Render a count with the right noun form, e.g. '1 row', '3 rows'."""
    noun = singular if number == 1 else (plural or f"{singular}s")
    return f"{number} {noun}"


def expected_keys(items: Sequence[dict], annotator_ids: Sequence[str]) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    for item in items:
        for response in item["responses"]:
            for annotator_id in annotator_ids:
                keys.add((item["item_id"], response["response_id"], annotator_id))
    return keys


def check_missing(
    annotations: Sequence[Annotation], items: Sequence[dict], annotator_ids: Sequence[str]
) -> Issue:
    present = {a.key for a in annotations}
    expected = expected_keys(items, annotator_ids)
    missing = sorted(expected - present)
    rows = [
        {"item_id": item_id, "response_id": response_id, "annotator_id": annotator_id}
        for item_id, response_id, annotator_id in missing
    ]
    return Issue(
        check="missing_rows",
        severity="fail" if rows else "pass",
        message=(
            f"{_count(len(rows), 'row')} of {len(expected)} expected annotation rows "
            "was never submitted"
            if len(rows) == 1
            else f"{len(rows)} of {len(expected)} expected annotation rows were never submitted"
        ),
        rows=rows,
    )


def check_duplicates(annotations: Sequence[Annotation]) -> list[Issue]:
    by_key: dict[tuple[str, str, str], list[Annotation]] = defaultdict(list)
    for annotation in annotations:
        by_key[annotation.key].append(annotation)

    exact: list[dict] = []
    conflicting: list[dict] = []
    for key, group in by_key.items():
        if len(group) < 2:
            continue
        first = group[0].scores
        identical = all(member.scores == first for member in group[1:])
        record = {
            "item_id": key[0],
            "response_id": key[1],
            "annotator_id": key[2],
            "occurrences": len(group),
            "scores": [member.scores for member in group],
        }
        if identical:
            exact.append(record)
        else:
            conflicting.append(record)

    return [
        Issue(
            check="duplicate_rows",
            severity="fail" if exact else "pass",
            message=(
                f"{_count(len(exact), 'annotation key')} submitted more than once with "
                "identical scores"
            ),
            rows=exact,
        ),
        Issue(
            check="conflicting_duplicates",
            severity="fail" if conflicting else "pass",
            message=(
                f"{_count(len(conflicting), 'annotation key')} submitted twice with different "
                "scores; the first copy is kept for scoring and the key is listed for review"
            ),
            rows=conflicting,
        ),
    ]


def check_invalid_values(annotations: Sequence[Annotation], raw_rows: Sequence[dict]) -> Issue:
    """Re-read the raw values so the report can name the offending value."""
    problems: list[dict] = []
    for raw in raw_rows:
        for dim in DIMENSION_NAMES:
            value = raw.get(dim)
            _score, error = _to_score(value)
            if error:
                problems.append(
                    {
                        "item_id": raw.get("item_id", ""),
                        "response_id": raw.get("response_id", ""),
                        "annotator_id": raw.get("annotator_id", ""),
                        "dimension": dim,
                        "value": "" if value is None else str(value),
                        "problem": error,
                    }
                )
    return Issue(
        check="invalid_values",
        severity="fail" if problems else "pass",
        message=(
            f"{_count(len(problems), 'score field')} blank, non-numeric or outside "
            f"{SCORE_MIN}-{SCORE_MAX}; those values are excluded from scoring"
        ),
        rows=problems,
    )


def check_orphans(annotations: Sequence[Annotation], items: Sequence[dict]) -> Issue:
    valid = {key for key in item_index(items)}
    orphans = [
        {"item_id": a.item_id, "response_id": a.response_id, "annotator_id": a.annotator_id}
        for a in annotations
        if (a.item_id, a.response_id) not in valid
    ]
    return Issue(
        check="orphan_rows",
        severity="fail" if orphans else "pass",
        message=(
            f"{_count(len(orphans), 'row')} "
            f"{'references' if len(orphans) == 1 else 'reference'} an item or response that is "
            "not in the dataset"
        ),
        rows=orphans,
    )


def deduplicate(annotations: Sequence[Annotation]) -> list[Annotation]:
    """Keep the first submission per annotation key.

    Duplicates are reported by check_duplicates() before this runs, so the
    reviewer still sees every copy; this function only decides which copy the
    downstream scoring uses.
    """
    seen: set[tuple[str, str, str]] = set()
    kept: list[Annotation] = []
    for annotation in annotations:
        if annotation.key in seen:
            continue
        seen.add(annotation.key)
        kept.append(annotation)
    return kept


def drop_orphans(annotations: Sequence[Annotation], valid_keys: set[tuple[str, str]]) -> list[Annotation]:
    return [a for a in annotations if a.item_key in valid_keys]


def read_raw_rows(paths: Iterable[str | Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with Path(path).open(encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


# --------------------------------------------------------------------------- #
# agreement
# --------------------------------------------------------------------------- #


def paired_scores(
    annotations: Sequence[Annotation], dimension: str
) -> list[tuple[tuple[str, str], float, float]]:
    """Return (item_key, annotator_1_score, annotator_2_score) for complete pairs."""
    by_item: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for annotation in annotations:
        score = annotation.scores.get(dimension)
        if score is None:
            continue
        by_item[annotation.item_key][annotation.annotator_id] = score

    pairs = []
    for item_key, scores in sorted(by_item.items()):
        annotators = sorted(scores)
        if len(annotators) == 2:
            pairs.append((item_key, scores[annotators[0]], scores[annotators[1]]))
    return pairs


def quadratic_weighted_kappa(
    first: Sequence[float], second: Sequence[float], min_rating: int = SCORE_MIN, max_rating: int = SCORE_MAX
) -> float:
    """Quadratic weighted Cohen's kappa for two raters on an ordered scale.

    Quadratic weights penalise large disagreements much more than small ones,
    which matches how a 5 vs 2 disagreement actually matters for training data.
    Returns 1.0 for perfect agreement and can go below 0 when agreement is
    worse than chance.
    """
    if len(first) != len(second):
        raise ValueError("rating lists must be the same length")
    if not first:
        return float("nan")

    size = max_rating - min_rating + 1

    def index(value: float) -> int:
        return int(round(value)) - min_rating

    observed = [[0.0] * size for _ in range(size)]
    for left, right in zip(first, second):
        observed[index(left)][index(right)] += 1

    total = float(len(first))
    count_first = Counter(int(round(v)) for v in first)
    count_second = Counter(int(round(v)) for v in second)

    numerator = 0.0
    denominator = 0.0
    for i in range(size):
        for j in range(size):
            weight = ((i - j) ** 2) / ((size - 1) ** 2)
            numerator += weight * observed[i][j] / total
            expected = count_first[i + min_rating] * count_second[j + min_rating] / total
            denominator += weight * expected / total

    if denominator == 0:
        return float("nan")
    return 1 - numerator / denominator


def agreement_report(annotations: Sequence[Annotation], annotator_ids: Sequence[str]) -> dict:
    per_dimension = {}
    for dimension in DIMENSION_NAMES:
        pairs = paired_scores(annotations, dimension)
        if not pairs:
            per_dimension[dimension] = {
                "pairs": 0,
                "exact_agreement": float("nan"),
                "within_one": float("nan"),
                "mean_abs_diff": float("nan"),
                "kappa_quadratic": float("nan"),
            }
            continue
        first = [p[1] for p in pairs]
        second = [p[2] for p in pairs]
        diffs = [abs(a - b) for a, b in zip(first, second)]
        per_dimension[dimension] = {
            "pairs": len(pairs),
            "exact_agreement": round(sum(1 for d in diffs if d == 0) / len(diffs), 4),
            "within_one": round(sum(1 for d in diffs if d <= 1) / len(diffs), 4),
            "mean_abs_diff": round(sum(diffs) / len(diffs), 4),
            "kappa_quadratic": round(quadratic_weighted_kappa(first, second), 4),
        }

    kappas = [v["kappa_quadratic"] for v in per_dimension.values() if v["pairs"]]
    all_pairs = [d for dim in DIMENSION_NAMES for d in
                 (abs(a - b) for _k, a, b in paired_scores(annotations, dim))]
    return {
        "annotators": list(annotator_ids),
        "per_dimension": per_dimension,
        "mean_kappa": round(sum(kappas) / len(kappas), 4) if kappas else float("nan"),
        "overall_exact_agreement": (
            round(sum(1 for d in all_pairs if d == 0) / len(all_pairs), 4) if all_pairs else float("nan")
        ),
        "overall_within_one": (
            round(sum(1 for d in all_pairs if d <= 1) / len(all_pairs), 4) if all_pairs else float("nan")
        ),
    }


def adjudication_queue(
    annotations: Sequence[Annotation], items: Sequence[dict], annotator_ids: Sequence[str]
) -> list[dict]:
    """Items where two annotators are at least ADJUDICATION_GAP apart on a dimension."""
    index = item_index(items)
    by_item: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(dict)
    for annotation in annotations:
        by_item[annotation.item_key][annotation.annotator_id] = {
            dim: score for dim, score in annotation.scores.items() if score is not None
        }

    queue: list[dict] = []
    for item_key, per_annotator in sorted(by_item.items()):
        if len(per_annotator) < 2:
            continue
        present = [a for a in annotator_ids if a in per_annotator]
        if len(present) < 2:
            continue
        left, right = per_annotator[present[0]], per_annotator[present[1]]
        gaps = {}
        for dim in DIMENSION_NAMES:
            if dim in left and dim in right:
                gap = abs(left[dim] - right[dim])
                if gap >= ADJUDICATION_GAP:
                    gaps[dim] = gap
        if not gaps:
            continue
        meta = index.get(item_key, {})
        queue.append(
            {
                "item_id": item_key[0],
                "response_id": item_key[1],
                "model": meta.get("model", "unknown"),
                "task_type": meta.get("task_type", "unknown"),
                "max_gap": max(gaps.values()),
                "dimensions_in_conflict": sorted(gaps),
                "scores": {present[0]: left, present[1]: right},
            }
        )
    queue.sort(key=lambda row: (-row["max_gap"], row["item_id"], row["response_id"]))
    return queue


# --------------------------------------------------------------------------- #
# top level
# --------------------------------------------------------------------------- #


def run_quality_checks(
    items: Sequence[dict], annotations_paths: Sequence[str | Path], annotator_ids: Sequence[str]
) -> dict:
    raw_rows = read_raw_rows(annotations_paths)
    annotations = load_annotations(annotations_paths)
    valid_keys = set(item_index(items))

    issues = [check_missing(annotations, items, annotator_ids)]
    issues.extend(check_duplicates(annotations))
    issues.append(check_invalid_values(annotations, raw_rows))
    issues.append(check_orphans(annotations, items))

    cleaned = drop_orphans(deduplicate(annotations), valid_keys)
    agreement = agreement_report(cleaned, annotator_ids)
    queue = adjudication_queue(cleaned, items, annotator_ids)

    responses = sum(len(item["responses"]) for item in items)
    expected = responses * len(annotator_ids)
    usable_rows = sum(
        1 for a in cleaned if all(a.scores.get(dim) is not None for dim in DIMENSION_NAMES)
    )
    per_annotator = {}
    for annotator_id in annotator_ids:
        rows = [a for a in cleaned if a.annotator_id == annotator_id]
        complete = [a for a in rows if all(a.scores.get(dim) is not None for dim in DIMENSION_NAMES)]
        per_annotator[annotator_id] = {
            "rows_received": sum(1 for r in raw_rows if r.get("annotator_id") == annotator_id),
            "rows_after_cleaning": len(rows),
            "rows_fully_scored": len(complete),
            "coverage": round(len(complete) / (expected / len(annotator_ids)), 4),
        }

    failed = [issue for issue in issues if issue.severity == "fail"]
    return {
        "dataset": {
            "items": len(items),
            "responses": len(valid_keys),
            "annotators": list(annotator_ids),
            "expected_rows": expected,
            "rows_received": len(raw_rows),
            "rows_used": len(cleaned),
            "rows_fully_scored": usable_rows,
            "completeness": round(len(cleaned) / expected, 4) if expected else float("nan"),
        },
        "per_annotator": per_annotator,
        "checks": [issue.as_dict() for issue in issues],
        "failed_checks": [issue.check for issue in failed],
        "agreement": agreement,
        "adjudication": {
            "count": len(queue),
            "gap_threshold": ADJUDICATION_GAP,
            "items": queue,
        },
        "_annotations": cleaned,
    }
