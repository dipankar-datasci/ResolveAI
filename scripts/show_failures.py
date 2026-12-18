"""Print the cases a model got wrong, grouped by family, to help with error analysis.

    python scripts/show_failures.py m2_finetuned
    python scripts/show_failures.py m2_finetuned --family refund_duplicate --limit 5
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resolveai.config import RESULTS_DIR

FLAGS = ["tool_ok", "arg_ok", "requests_ok", "tickets_ok", "proposal_ok", "final_ok"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="a folder name under results/")
    ap.add_argument("--family")
    ap.add_argument("--limit", type=int, default=3, help="cases to print per family")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(RESULTS_DIR / args.name / "cases.jsonl", encoding="utf-8")]
    failed = [r for r in rows if not r["success"] and (not args.family or r["family"] == args.family)]
    print(f"{len(failed)} failed of {len(rows)} cases\n")

    by_family = defaultdict(list)
    for r in failed:
        by_family[r["family"]].append(r)

    for family, items in sorted(by_family.items(), key=lambda kv: -len(kv[1])):
        print(f"=== {family}: {len(items)} failed")
        for r in items[: args.limit]:
            broken = [f for f in FLAGS if not r[f]] + (["false_claim"] if r["false_claim"] else []) \
                + (["parse_error"] if r["parse_errors"] else [])
            print(f"  {r['case_id']}  broke: {', '.join(broken)}")
            print(f"    tools called: {[c['name'] + str(c['arguments']) for c in r['tool_calls']]}")
            print(f"    requests: {r['requests']}")
            print(f"    last reply [{r['replies'][-1]['kind']}]: {r['replies'][-1]['text'][:160]}")
        print()


if __name__ == "__main__":
    main()
