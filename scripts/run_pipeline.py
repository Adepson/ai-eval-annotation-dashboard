"""Run the whole workflow: quality checks, scoring, report and figures.

    python scripts/run_pipeline.py

Writes reports/summary.json, reports/quality_report.md and three figures under
reports/figures/. The dashboard reads reports/summary.json, so run this first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aqd.evaluate import build_evaluation  # noqa: E402
from aqd.quality import load_items, read_raw_rows, run_quality_checks  # noqa: E402
from aqd.report import build_artifacts  # noqa: E402

DEFAULT_ITEMS = ROOT / "data" / "demo_items.jsonl"
DEFAULT_ANNOTATIONS = [
    ROOT / "data" / "annotations_ann_01.csv",
    ROOT / "data" / "annotations_ann_02.csv",
]
DEFAULT_REPORTS = ROOT / "reports"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=DEFAULT_ITEMS)
    parser.add_argument("--annotations", type=Path, nargs="+", default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    items = load_items(args.items)
    # Read the annotator ids from the data, not from the file names, so a
    # renamed export cannot silently change who is being compared.
    annotators = sorted(
        {
            row["annotator_id"].strip()
            for row in read_raw_rows(args.annotations)
            if (row.get("annotator_id") or "").strip()
        }
    )

    quality = run_quality_checks(items, args.annotations, annotators)
    cleaned = quality["_annotations"]
    evaluation = build_evaluation(items, cleaned, quality["adjudication"]["items"], annotators)
    artifacts = build_artifacts(items, quality, evaluation, args.out_dir, args.out_dir / "figures")

    if not args.quiet:
        dataset = quality["dataset"]
        print("dataset")
        print(f"  items             {dataset['items']}")
        print(f"  responses         {dataset['responses']}")
        print(f"  rows received     {dataset['rows_received']} of {dataset['expected_rows']} expected")
        print(f"  completeness      {dataset['completeness']:.1%}")

        print("quality checks")
        for check in quality["checks"]:
            status = "FAIL" if check["severity"] == "fail" else "ok  "
            print(f"  {status} {check['check']:<22} {check['message']}")

        print("agreement")
        for dim, stats in quality["agreement"]["per_dimension"].items():
            print(
                f"  {dim:<22} kappa {stats['kappa_quadratic']:.2f}  "
                f"exact {stats['exact_agreement']:.0%}  within-1 {stats['within_one']:.0%}  "
                f"n={stats['pairs']}"
            )
        print(f"  adjudication queue {quality['adjudication']['count']} items")

        print("models")
        for model in evaluation["ranking"]:
            stats = evaluation["models"][model]
            print(
                f"  {model:<10} composite {stats['mean_composite']:.2f}  "
                f"pass rate {stats['pass_rate']:.0%}  n={stats['scored']}"
            )

        print("artifacts")
        print(f"  {artifacts['summary'].relative_to(ROOT)}")
        print(f"  {artifacts['report'].relative_to(ROOT)}")
        for figure in artifacts["figures"]:
            print(f"  {figure.relative_to(ROOT)}")

    print(json.dumps({"model_ranking": evaluation["ranking"]}, indent=None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
