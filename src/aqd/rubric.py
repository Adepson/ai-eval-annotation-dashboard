"""The scoring rubric: dimensions, weights, anchors and grade bands.

The rubric is the single source of truth for the workflow. The scoring script,
the quality checks and the dashboard all import it, so a reviewer can read one
file to understand how a response is judged.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Dimension:
    name: str
    label: str
    weight: float
    question: str
    anchors: dict[int, str] = field(default_factory=dict)

    def anchor(self, score: int) -> str:
        return self.anchors.get(score, "")


# Weights are explicit and sum to 1.0. Accuracy carries the most weight because
# an incorrect answer is usually worse than an awkward one.
DIMENSIONS: tuple[Dimension, ...] = (
    Dimension(
        name="accuracy",
        label="Accuracy",
        weight=0.45,
        question="Is every claim the response makes true, and is anything important missing?",
        anchors={
            1: "Central claim is wrong, or the response contradicts itself.",
            2: "Mostly wrong: one correct detail surrounded by invented facts.",
            3: "Partly correct, with a material error or a significant omission.",
            4: "Correct, with a minor overstatement or an imprecise detail.",
            5: "Fully correct and appropriately hedged where the source is uncertain.",
        },
    ),
    Dimension(
        name="relevance",
        label="Relevance",
        weight=0.25,
        question="Does the response answer the question that was asked?",
        anchors={
            1: "Does not address the question at all.",
            2: "Addresses a different question, or buries the answer in unrelated text.",
            3: "On topic but padded, or only partly answers the question.",
            4: "Answers the question directly with little wasted text.",
            5: "Answers the question directly and adds only context the reader needs.",
        },
    ),
    Dimension(
        name="instruction_following",
        label="Instruction following",
        weight=0.30,
        question="Does the response obey the explicit constraints in the prompt?",
        anchors={
            1: "Ignores a hard constraint such as a required format or length.",
            2: "Breaks a constraint while getting the content broadly right.",
            3: "Follows the main request but slips on a secondary constraint.",
            4: "Follows the constraints, with one small deviation.",
            5: "Follows every explicit constraint, including format, length and language.",
        },
    ),
)

DIMENSION_NAMES: tuple[str, ...] = tuple(d.name for d in DIMENSIONS)
WEIGHTS: dict[str, float] = {d.name: d.weight for d in DIMENSIONS}

SCORE_MIN = 1
SCORE_MAX = 5

# Below this composite score a response is treated as not usable for training.
PASS_THRESHOLD = 3.5

# A difference of two points or more on any dimension sends an item to
# adjudication. One point is treated as ordinary annotator noise.
ADJUDICATION_GAP = 2

GRADE_BANDS: tuple[tuple[float, str], ...] = (
    (4.5, "Excellent"),
    (3.5, "Strong"),
    (2.5, "Mixed"),
    (0.0, "Weak"),
)


def composite(scores: dict[str, float]) -> float:
    """Weighted composite of the dimension scores on a 1-5 scale."""
    missing = [name for name in DIMENSION_NAMES if name not in scores]
    if missing:
        raise ValueError(f"missing dimension scores: {missing}")
    total = sum(scores[name] * WEIGHTS[name] for name in DIMENSION_NAMES)
    return round(total, 4)


def grade(value: float) -> str:
    for floor, label in GRADE_BANDS:
        if value >= floor:
            return label
    return "Weak"


def passes(value: float) -> bool:
    return value >= PASS_THRESHOLD


def rubric_summary() -> str:
    """Plain-text rendering of the rubric, used in the generated report."""
    lines = ["| Dimension | Weight | Question |", "| --- | --- | --- |"]
    for dim in DIMENSIONS:
        lines.append(f"| {dim.label} | {dim.weight:.2f} | {dim.question} |")
    lines.append("")
    lines.append(f"Composite = weighted sum of the three scores, on a {SCORE_MIN}-{SCORE_MAX} scale.")
    lines.append(f"Pass threshold is {PASS_THRESHOLD}; anything at or above it is usable for training.")
    return "\n".join(lines)
