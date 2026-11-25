"""Run the 10 test questions and report the two headline numbers.

    uv run python -m scripts.run_eval            # real run: needs OPENAI_API_KEY + index
    uv run python -m scripts.run_eval --only f1 c1

1. Answer accuracy: a question counts as correct when every `must_include` value from
   eval/questions.jsonl appears in the report (numbers compared with the same rounding-
   aware matcher the verifier uses). Unanswerable questions are correct when the report
   says the information was not found and makes no numeric claims.
   Fill in `must_include` by hand from the filings first; questions still marked TODO
   are run but reported as "ungraded".
2. Citation support rate: supported claims / all claims, as judged by the verify node.
   That is the system grading itself, so the script also writes every claim with its
   cited quotes to a CSV for a manual spot-check; the README number should come from
   that manual check.
"""

import argparse
import asyncio
import csv
import json

from app.agent.citations import is_no_info_statement, strip_citations
from app.agent.numbers import check_numbers, extract_quantities
from app.config import BACKEND_DIR, get_settings
from scripts.common import make_deps, run_question

EVAL_DIR = BACKEND_DIR / "eval"
OUT_DIR = BACKEND_DIR / "data" / "eval_results"


def contains(report: str, expected: str) -> bool:
    """`expected` may list alternatives separated by "|" ("CCG|Client Computing")."""
    for alt in expected.split("|"):
        alt = alt.strip()
        if extract_quantities(alt):
            # quotes=[]: no derived percentages here, the report must state the number.
            _, missing = check_numbers(alt, [report], quotes=[])
            if not missing:
                return True
        elif alt.lower() in report.lower():
            return True
    return False


def grade(item: dict, report: dict) -> str:
    text = report["report"]
    if item["type"] == "unanswerable":
        numeric = any(extract_quantities(strip_citations(c["text"])) for c in report["claims"])
        return "correct" if is_no_info_statement(text) and not numeric else "wrong"
    must = item.get("must_include") or []
    if not must or any(m.startswith("TODO") for m in must):
        return "ungraded"
    return "correct" if all(contains(text, m) for m in must) else "wrong"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--offline", action="store_true", help="pipeline check with the fake LLM")
    args = ap.parse_args()

    settings = get_settings()
    deps = await make_deps(settings, args.offline)
    items = [json.loads(line) for line in (EVAL_DIR / "questions.jsonl").open() if line.strip()]
    if args.only:
        items = [i for i in items if i["id"] in args.only]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, grades = [], {}
    supported = total = 0
    cost = 0.0
    for item in items:
        _, report = await run_question(deps, item["question"])
        if report is None:
            grades[item["id"]] = "error"
            continue
        grades[item["id"]] = grade(item, report)
        (OUT_DIR / "reports").mkdir(exist_ok=True)
        (OUT_DIR / "reports" / f"{item['id']}.json").write_text(json.dumps(report, indent=1))
        supported += report["supported_claims"]
        total += report["total_claims"]
        cost += report["total_cost_usd"]
        evidence = {e["id"]: e for e in report["evidence"]}
        for claim, check in zip(report["claims"], report["checks"], strict=True):
            rows.append(
                {
                    "question_id": item["id"],
                    "claim": claim["text"],
                    "verifier_supported": check["supported"],
                    "reasons": "; ".join(check["reasons"]),
                    "cited_quotes": " || ".join(
                        f"[{c}] {evidence[c]['quote']}" for c in claim["citations"] if c in evidence
                    ),
                    "manual_supported": "",  # fill in by hand
                }
            )
        print(
            f"{item['id']:4} {grades[item['id']]:9} claims {report['supported_claims']}/"
            f"{report['total_claims']}  ${report['total_cost_usd']:.4f}"
        )

    with (OUT_DIR / "claims.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["question_id"])
        writer.writeheader()
        writer.writerows(rows)

    graded = [g for g in grades.values() if g in ("correct", "wrong")]
    correct = sum(g == "correct" for g in graded)
    print("\n=== summary ===")
    print(
        f"answer accuracy:        {correct}/{len(graded)} graded "
        f"({len(grades) - len(graded)} ungraded/error)"
    )
    print(
        f"citation support (self): {supported}/{total} claims"
        + (f" = {supported / total:.0%}" if total else "")
    )
    print(f"total cost:             ${cost:.4f}")
    print(f"claims for manual review: {OUT_DIR / 'claims.csv'}")
    (OUT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "grades": grades,
                "supported_claims": supported,
                "total_claims": total,
                "cost_usd": cost,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
