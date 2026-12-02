"""Two-demonstration table: successes of a two_demo model per view (S_Spatial = share_location, S_Object =
share_object) and level (Suite 1 tiers A/B/C, Suite 2 groups seen/unseen/reserved), from scripts/eval_two_demo.sh.

Every case of a view must have exactly one result, prompted with two supports; the percentage is over all cases of
the view (Suite 1 432, Suite 2 180).

Usage: python -m bpp_optic.summarize_two_demo --suite {1,2} --results OUT [--optic DIR] [--output FILE.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CASES = {1: "benchmarks/suite1/cases_two_demo.jsonl", 2: "benchmarks/suite2/cases_two_demo.jsonl"}
LEVEL = {1: ("tier", ("A", "B", "C")), 2: ("group", ("seen", "unseen", "reserved"))}
VIEWS = (("share_location", "S_Spatial"), ("share_object", "S_Object"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=int, choices=sorted(CASES), required=True)
    parser.add_argument("--results", type=Path, required=True, help="eval_two_demo.sh OUT")
    parser.add_argument("--optic", type=Path, default=Path(__file__).resolve().parents[3], help="OPTIC repository")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = read_jsonl(args.optic / CASES[args.suite])
    rows = {}
    for path in sorted(args.results.glob("*/results.jsonl")):
        for row in read_jsonl(path):
            if row["evaluation_job_id"] in rows:
                raise ValueError(f"Two results for {row['evaluation_job_id']}")
            rows[row["evaluation_job_id"]] = row
    key, levels = LEVEL[args.suite]
    lines = [f"| view | {' | '.join(levels)} | all |", "|---" * (len(levels) + 2) + "|"]
    for view, name in VIEWS:
        selected = [case for case in cases if case["view"] == view]
        missing = [case["evaluation_job_id"] for case in selected if case["evaluation_job_id"] not in rows]
        if missing:
            raise ValueError(f"{view}: {len(missing)} of {len(selected)} cases have no result, e.g. {missing[0]}")
        for case in selected:
            count = rows[case["evaluation_job_id"]].get("policy", {}).get("support_count", 2)
            if count != 2:
                raise ValueError(f"{case['evaluation_job_id']} was prompted with {count} supports")
        cells = []
        for level in (*levels, None):
            subset = [case for case in selected if level is None or case[key] == level]
            wins = sum(bool(rows[case["evaluation_job_id"]]["success"]) for case in subset)
            cells.append(f"{wins}/{len(subset)} ({100 * wins / len(subset):.1f}%)")
        lines.append(f"| {name} ({view}) | {' | '.join(cells)} |")
    table = "\n".join(lines) + "\n"
    print(table, end="")
    if args.output:
        args.output.write_text(table)


if __name__ == "__main__":
    main()
