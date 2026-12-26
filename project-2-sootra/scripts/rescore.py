"""Re-score an existing evaluation report against the current question set.

No model is loaded and no answer is changed: scoring in sootra/evaluation.py is a
pure function of the question definition and the saved response, so when a
must_include / must_exclude pattern is refined after an evaluation run the saved
answers can be re-scored deterministically and the changes audited.

Usage:
    python scripts/rescore.py            # dry run: print every score change
    python scripts/rescore.py --write    # update reports/evaluation.json in place

The script records a "rescoring" block in the report listing exactly which fields
changed for which question and mode, and keeps the original generated_utc.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import DELTA_KEYS, _score_from_entry, write_report  # noqa: E402
from sootra.config import EVALUATION_PATH, QUESTIONS_PATH  # noqa: E402
from sootra.evaluation import score_answer, summarize_answers  # noqa: E402

TRACKED = (
    "passed",
    "refused",
    "fact_coverage",
    "facts_covered",
    "facts_total",
    "facts_matched",
    "excluded_matches",
    "contradiction_free",
    "citation_count",
    "cited_in_gold",
    "citations_outside_gold",
    "citation_precision",
    "cites_gold",
    "gold_doc_recall",
    "abstained",
)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="Re-score saved Sootra evaluation answers")
    parser.add_argument("--report", default=str(EVALUATION_PATH))
    parser.add_argument("--questions", default=str(QUESTIONS_PATH))
    parser.add_argument("--write", action="store_true", help="update the report in place")
    parser.add_argument("--note", default="", help="audit note stored with the rescoring record (what patterns changed and why)")
    args = parser.parse_args()

    report_path = Path(args.report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    question_data = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    items = {item["id"]: item for item in question_data["questions"]}

    changes: list[dict] = []
    for mode in ("baseline", "improved"):
        block = report.get("answer_comparison", {}).get(mode)
        if not block or not block.get("results"):
            continue
        rescored: list[dict] = []
        for entry in block["results"]:
            item = items[entry["question_id"]]
            response = entry["response"]
            new_score = score_answer(item, response)
            new_entry = {
                "question_id": item["id"],
                "category": item.get("category"),
                "label": item.get("label", ""),
                "question": item["question"],
                **new_score,
                "response": response,
            }
            diff = {
                field: {"before": entry.get(field), "after": new_entry.get(field)}
                for field in TRACKED
                if entry.get(field) != new_entry.get(field)
            }
            if diff:
                changes.append({"mode": mode, "question_id": item["id"], "changed": diff})
            rescored.append(new_entry)
        block["results"] = rescored
        block["summary"] = summarize_answers([_score_from_entry(e) for e in rescored])

    base = report.get("answer_comparison", {}).get("baseline", {}).get("summary")
    imp = report.get("answer_comparison", {}).get("improved", {}).get("summary")
    if base and imp:
        report["answer_comparison"]["delta"] = {
            key: (
                round(imp[key] - base[key], 4)
                if isinstance(imp.get(key), (int, float)) and isinstance(base.get(key), (int, float))
                else None
            )
            for key in DELTA_KEYS
        }

    print(f"{len(changes)} score change(s) from {question_data.get('name', 'question set')}:")
    for change in changes:
        print(f"  {change['mode']} {change['question_id']}")
        for field, values in change["changed"].items():
            print(f"    {field}: {values['before']!r} -> {values['after']!r}")
    if base and imp:
        print("baseline summary:", json.dumps(base, ensure_ascii=False))
        print("improved summary:", json.dumps(imp, ensure_ascii=False))
        print("delta:", json.dumps(report["answer_comparison"]["delta"], ensure_ascii=False))

    if args.write:
        history = report.setdefault("rescoring", [])
        history.append(
            {
                "rescored_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "script": "scripts/rescore.py",
                "answers_changed": False,
                "note": args.note,
                "changes": changes,
            }
        )
        write_report(report_path, report)
        print(f"updated {report_path}")
    else:
        print("dry run: pass --write to update the report")


if __name__ == "__main__":
    main()
