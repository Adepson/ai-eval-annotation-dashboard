# Evaluation and annotation quality report

Generated from inputs fingerprint `a3bd4e3c452b` by `scripts/run_pipeline.py`. That fingerprint is a SHA-256 over `data/` and `src/`, not a clock reading, so re-running the pipeline on a fresh clone reproduces this file byte for byte and leaves the working tree clean. Set `SOURCE_DATE_EPOCH` if you want a date recorded alongside it.

All data in this repository is a small demo set built for this project: example prompts, example responses and example annotations. It is a demonstration of the workflow rather than a benchmark result.

## 1. Dataset

| Metric | Value |
| --- | --- |
| Items (prompts) | 20 |
| Model responses | 40 |
| Annotators | ann_01, ann_02 |
| Expected annotation rows | 80 |
| Rows received | 79 |
| Rows used after cleaning | 74 |
| Completeness | 92.5% |

## 2. Quality checks

| Check | Status | Detail |
| --- | --- | --- |
| `missing_rows` | FAIL | 6 of 80 expected annotation rows were never submitted |
| `duplicate_rows` | FAIL | 3 annotation keys submitted more than once with identical scores |
| `conflicting_duplicates` | FAIL | 1 annotation key submitted twice with different scores; the first copy is kept for scoring and the key is listed for review |
| `invalid_values` | FAIL | 3 score fields blank, non-numeric or outside 1-5; those values are excluded from scoring |
| `orphan_rows` | FAIL | 1 row references an item or response that is not in the dataset |

### Rows that need attention

**missing_rows**

| Item | Response | Annotator |
| --- | --- | --- |
| ext_01 | b | ann_02 |
| fqa_02 | a | ann_02 |
| fqa_04 | a | ann_02 |
| ins_02 | a | ann_02 |
| saf_01 | a | ann_02 |
| sum_02 | b | ann_02 |

**duplicate_rows**

| Item | Response | Annotator | Copies |
| --- | --- | --- | --- |
| sum_01 | a | ann_01 | 2 |
| ext_01 | a | ann_01 | 2 |
| fqa_06 | b | ann_02 | 2 |

**conflicting_duplicates**

| Item | Response | Annotator | Copies |
| --- | --- | --- | --- |
| sum_04 | a | ann_02 | 2 |

**invalid_values**

| Item | Response | Annotator | Dimension | Value | Problem |
| --- | --- | --- | --- | --- | --- |
| sum_03 | b | ann_01 | instruction_following | `` | blank |
| fqa_07 | b | ann_02 | relevance | `0` | out_of_range |
| ins_03 | b | ann_02 | accuracy | `6` | out_of_range |

**orphan_rows**

| Item | Response | Annotator |
| --- | --- | --- |
| fqa_99 | a | ann_01 |

## 3. Inter-rater agreement

| Dimension | Pairs | Exact agreement | Within 1 point | Mean abs. difference | Quadratic kappa |
| --- | --- | --- | --- | --- | --- |
| Accuracy | 33 | 84.9% | 87.9% | 0.27 | 0.83 |
| Relevance | 33 | 90.9% | 100.0% | 0.09 | 0.89 |
| Instruction following | 33 | 90.9% | 97.0% | 0.12 | 0.94 |

Mean kappa across dimensions: **0.89**. Overall exact agreement 88.9%, within one point 95.0%.

Kappa is quadratic weighted, so a 5 vs 2 disagreement costs much more than 5 vs 4. Anything below roughly 0.6 on a five-point scale means the rubric wording, not the annotator, needs another pass.

Pairs are complete two-annotator pairs, counted per dimension. The 40 responses lose a pair when an annotator never submitted that row and when a submitted score for that dimension is blank or out of range, which is why the pair count is lower than the number of responses. A conflicting duplicate does not remove a pair: the first copy is kept for scoring and the key is flagged in section 2.

## 4. Adjudication queue

5 responses differ by at least 2 points on at least one dimension. These rows are marked provisional rather than silently averaged.

| Item | Model | Task | Conflicting dimensions | Max gap |
| --- | --- | --- | --- | --- |
| ext_02 (a) | Model A | extraction | accuracy | 2 |
| fqa_02 (b) | Model B | factual_qa | accuracy | 2 |
| ins_01 (a) | Model A | instruction_following | instruction_following | 2 |
| saf_02 (b) | Model B | safety | accuracy | 2 |
| sum_03 (b) | Model B | summarization | accuracy | 2 |

## 5. Model comparison

| Model | Responses | Mean composite | Accuracy | Relevance | Instruction following | Pass rate |
| --- | --- | --- | --- | --- | --- | --- |
| Model A | 20 | 4.59 | 4.67 | 4.12 | 4.85 | 100% |
| Model B | 20 | 3.53 | 3.40 | 4.10 | 3.25 | 35% |

Head to head across 20 items: Model A wins 18, Model B wins 2, ties 0.

### By task type

| Task type | Responses | Model A | Model B |
| --- | --- | --- | --- |
| extraction | 4 | 4.15 | 3.62 |
| factual_qa | 16 | 4.65 | 3.73 |
| instruction_following | 8 | 4.63 | 3.35 |
| safety | 4 | 4.65 | 2.96 |
| summarization | 8 | 4.62 | 3.54 |

### Does the ranking depend on one annotator?

| Annotator | Model A | Model B |
| --- | --- | --- |
| ann_01 | 4.62 | 3.52 |
| ann_02 | 4.49 | 3.47 |

The winner is the same for every annotator in isolation.

## 6. Rubric

| Dimension | Weight | Question |
| --- | --- | --- |
| Accuracy | 0.45 | Is every claim the response makes true, and is anything important missing? |
| Relevance | 0.25 | Does the response answer the question that was asked? |
| Instruction following | 0.30 | Does the response obey the explicit constraints in the prompt? |

Composite = weighted sum of the three scores, on a 1-5 scale.
Pass threshold is 3.5; anything at or above it is usable for training.

## 7. Method notes and limits

- Scores are averaged across annotators only where a value exists; a missing row is not imputed and not treated as zero.
- Duplicate rows collapse to the first submission before scoring, identical copies and conflicting copies alike. Every duplicate is still listed in section 2, and a conflicting duplicate keeps its first copy but is flagged there for review rather than trusted silently.
- With two annotators and a single pass, kappa is a diagnostic of the rubric, not a measurement of annotator skill. Six adjudication cases out of this sample is a prompt to rewrite anchors, not to grade people.
- The sample is deliberately small. Treat every number here as a demonstration of the workflow rather than a benchmark result.
