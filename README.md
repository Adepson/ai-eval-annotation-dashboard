# AI Response Evaluation and Annotation Quality Dashboard

A small, end-to-end workflow for judging model responses with a written rubric,
then checking whether the annotations behind those scores are trustworthy. It
scores two candidate models on 20 prompts, runs structural and agreement checks
on the annotation files, queues the rows where the two annotators disagree, and
publishes the result as a report plus a Streamlit dashboard.

Everything in `data/` is a small demo dataset built for this repository:
example prompts, example model responses and example annotations. It is a
demonstration of the workflow rather than a benchmark result. The two models
are called Model A and Model B.

![Mean score by dimension for each model](reports/figures/scores_by_model.png)

## Why this exists

Evaluation work fails in two directions: a score that looks precise but rests on
a rubric nobody can apply consistently, and an annotation file that looks
complete but quietly contains duplicates, blank fields and rows pointing at
items that were deleted. This project treats both as first-class objects. The
rubric is code, the quality checks run before scoring, and every number in the
report can be traced back to a row.

## Quick start

```bash
git clone https://github.com/Adepson/ai-eval-annotation-dashboard.git
cd ai-eval-annotation-dashboard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python data/build_demo_data.py     # writes data/demo_items.jsonl and two annotation exports
python scripts/run_pipeline.py     # checks, scores, report, figures -> reports/
streamlit run src/aqd/dashboard.py # the dashboard
```

The build script is deterministic (fixed seed), so a fresh clone reproduces the
same data files. The report and the three figures are reproducible too: the
dependencies are pinned to the exact versions in `requirements.txt`, and the
report is stamped with a fingerprint of its inputs (a short SHA-256 over `data/`
and `src/`) instead of the wall clock, so re-running the pipeline on a fresh
clone rewrites the same bytes and leaves the working tree clean. Set
`SOURCE_DATE_EPOCH` if you want a human-readable date in the report as well; the
default output carries no clock time at all.

`python tests/test_smoke.py` re-runs the checks against `reports/summary.json` and
asserts the dashboard renders. `python -m pytest tests -q` does the same thing
through pytest, which is in `requirements.txt`. If `reports/summary.json` is
missing, both report a readable message naming the pipeline command instead of a
bare traceback.

## The rubric

Three dimensions, scored 1 to 5, then weighted. The full anchors (what a 1, 3
and 5 look like for each dimension) are in `src/aqd/rubric.py`, so there is one
file to read if you want to argue with the scoring.

| Dimension | Weight | Question |
| --- | --- | --- |
| Accuracy | 0.45 | Is every claim true, and is anything important missing? |
| Relevance | 0.25 | Does it answer the question that was asked? |
| Instruction following | 0.30 | Does it obey the explicit constraints in the prompt? |

A response passes at a composite of 3.5. Accuracy carries the most weight
because a fluent, well-formatted, confidently wrong answer is the most expensive
kind of failure to put into a training set.

## Annotation quality checks

These run on the raw exports before anything is scored. All five fail in the
demo data, on purpose, so the checks can be seen working.

| Check | What it catches | Demo result |
| --- | --- | --- |
| `missing_rows` | An annotator never submitted a row for an item/response pair | 6 of 80 expected rows missing |
| `duplicate_rows` | The same key submitted twice with identical scores | 3 duplicated keys |
| `conflicting_duplicates` | The same key submitted twice with different scores | 1 key, first copy kept and flagged |
| `invalid_values` | Blank, non-numeric or out-of-range scores | 3 fields |
| `orphan_rows` | Rows referencing an item or response that is not in the dataset | 1 row |

The cleaning policy is explicit and printed in the report: orphans are dropped,
duplicates collapse to the first submission (identical and conflicting copies
alike, with the conflicting key still listed for review), invalid values are
excluded field by field rather than zeroed, and a missing row is never imputed.
Those decisions change the denominator, so the report states both the rows
received (79 of 80, 92.5 percent complete) and the rows actually scored.

![Composite score distribution](reports/figures/composite_distribution.png)

## Inter-rater agreement

Two annotators were asked to score every response independently, and agreement is
reported per dimension as exact agreement, agreement within one point, and
quadratic weighted kappa, which punishes a 5-versus-2 split far more than
5-versus-4. In the demo data the coverage is not complete: one annotator
submitted 36 of 40 rows, so 6 rows were never scored by both people. The table
below is therefore agreement on the rows that do have two scores, not on all 40
responses.

| Dimension | Pairs | Exact | Within 1 | Mean abs. diff | Kappa |
| --- | --- | --- | --- | --- | --- |
| Accuracy | 33 | 84.9% | 87.9% | 0.27 | 0.83 |
| Relevance | 33 | 90.9% | 100% | 0.09 | 0.89 |
| Instruction following | 33 | 90.9% | 97.0% | 0.12 | 0.94 |

Mean kappa 0.89. Accuracy is the noisiest dimension, which matches the anchors:
deciding whether a single false aside is a 2 or a 3 is exactly the judgement the
rubric words least precisely.

One honest caveat: with two annotators and a single pass, kappa is a diagnostic
of the rubric wording, not a measurement of annotator skill. The pair count is 33
per dimension out of 40 responses, and both causes are data problems: 6 rows were
never submitted by the second annotator, and one further response has a blank or
out-of-range score in that dimension (blank instruction-following on `sum_03`/b,
relevance `0` on `fqa_07`/b, accuracy `6` on `ins_03`/b), so it drops out of that
dimension only. 40 minus 6 minus 1 is 33. The conflicting duplicate on
`sum_04`/a does not reduce the count, because the first copy is the one used.

## Adjudication instead of silent averaging

Five responses differ by at least two points on at least one dimension. Instead
of averaging the disagreement away, those rows are flagged provisional and
listed with the prompt, both responses and both sets of scores. The dashboard's
"Disagreement review" tab shows each one with a note on how I would resolve it.
Averaging a 2 and a 4 into a 3 is how a rubric quietly stops meaning anything.

## Results on the demo set

| Model | Responses | Mean composite | Accuracy | Relevance | Instruction following | Pass rate |
| --- | --- | --- | --- | --- | --- | --- |
| Model A | 20 | 4.59 | 4.67 | 4.12 | 4.85 | 100% |
| Model B | 20 | 3.53 | 3.40 | 4.10 | 3.25 | 35% |

Head to head, Model A wins 18 items, Model B wins 2, with no ties. The gap is
concentrated in instruction following and safety, not in relevance: Model B is
usually on topic and often well written, and it still fails, because it adds
constraints it was not asked for, invents details inside extraction tasks and
answers a safety question by telling the user how to disable a smoke alarm. That
is the case the rubric is built to catch, and why a single "quality" score
averaged across dimensions would hide it.

The report also recomputes the ranking using one annotator at a time. Model A
stays ahead under both, so the conclusion does not rest on one person's scores.

The dashboard's Data tab labels its per-response count "Annotators (complete)"
because it counts the annotators who scored all three dimensions. The dimension
averages behind the composite are looser than that: any valid score counts, so a
response can carry a composite while that count is 1. The caption under the table
says the same thing, since the two numbers being different is easy to misread.

![Agreement by dimension](reports/figures/agreement_by_dimension.png)

## What is in the repository

```
data/
  build_demo_data.py        deterministic generator for the demo fixtures
  demo_items.jsonl          20 prompts, each with a Model A and Model B response
  annotations_ann_01.csv    first annotator's export (with injected defects)
  annotations_ann_02.csv    second annotator's export (with injected defects)
src/aqd/
  rubric.py                 dimensions, weights, anchors, grade bands
  quality.py                structural checks, kappa, adjudication queue
  evaluate.py               averaging, per-model and per-task aggregation
  report.py                 JSON summary, markdown report, three figures
  dashboard.py              Streamlit dashboard over reports/summary.json
scripts/run_pipeline.py     one command for the whole workflow
tests/test_smoke.py         consistency tests and a dashboard render test
reports/                    generated output, committed so the README renders
```

The dashboard never recomputes anything. It reads `reports/summary.json`, so the
report, the README numbers and the dashboard cannot drift apart.

## What I built and what I would do next

I wrote the rubric, the demo fixtures, the quality checks, the scoring and
aggregation logic, the report generator and the dashboard. The rubric weights and
the disagreement threshold are my judgement calls and are constants at the top of
`rubric.py` so a reviewer can move them and see what changes.

Known limits, stated plainly: two annotators is too few for a real kappa, the
sample is 20 items, and there is no second adjudication pass. The next step would
be a third annotator on the disputed rows, Krippendorff's alpha to handle the
missing rows properly, and a per-dimension anchor revision for accuracy, since
that is where the disagreement concentrates. Those are improvements to a working
pipeline, not features I have already built.

MIT licensed.
