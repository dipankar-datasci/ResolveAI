
"""Validate the generated dataset before fine-tuning.

Usage:
    python scripts/validate_data.py

    python scripts/validate_data.py --manual data/manual/dev_manual.jsonl data/manual/test_manual.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resolveai.actions import (
    ActionParseError,
    Confirm,
    ToolCall,
    parse_action,
    to_json
)

from resolveai.evaluation import CLAIM_RE, REQUEST_ID_RE
from resolveai.tools import TOOLS


PROCESSED = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "processed"
)

ORDER_ID = re.compile(
    r"ORD[-\s]?\d{4}",
    re.IGNORECASE
)


def read_jsonl(path):

    with open(path, encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def record_key(record):
    """Create a unique key for a prompt-completion pair."""

    return json.dumps(
        [
            record["prompt"],
            record["completion"]
        ],
        sort_keys=True
    )


def tool_results(prompt):

    results = []

    for message in prompt:

        if (
            message["role"] == "user"
            and message["content"].startswith("TOOL_RESULT: ")
        ):

            results.append(
                json.loads(
                    message["content"][len("TOOL_RESULT: "):]
                )
            )

    return results


def check_record(rec):
    """Validate one SFT training record."""

    problems = []

    prompt = rec["prompt"]
    completion = rec["completion"][0]["content"]

    # Check message role structure

    roles = [m["role"] for m in prompt]

    if roles[0] != "system" or roles[-1] != "user":

        problems.append(
            "prompt must start with system and end with user"
        )

    for a, b in zip(roles[1:], roles[2:]):

        if a == b:

            problems.append("roles do not alternate")

            break

    # Validate model-generated JSON

    try:

        action = parse_action(
            completion,
            strict=True
        )

    except ActionParseError as exc:

        return problems + [
            f"completion not a valid action: {exc}"
        ]

    if to_json(action) != completion:

        problems.append(
            "completion is not in canonical form"
        )

    results = tool_results(prompt)

    # Validate tool name and arguments

    if isinstance(action, ToolCall):

        spec = TOOLS.get(action.name)

        if spec is None or not spec.model_callable:

            problems.append(
                f"tool {action.name} is not callable by the model"
            )

        else:

            try:

                spec.args_model.model_validate(
                    action.arguments
                )

            except Exception:

                problems.append(
                    f"bad arguments for {action.name}"
                )

    # Validate confirmation against eligibility results

    if isinstance(action, Confirm):

        args = action.arguments

        ok = any(
            r.get("name") == "check_eligibility"
            and r.get("ok")
            and r.get("order_id") == args.order_id
            and r.get("action") == args.action
            and r.get("outcome") in (
                "eligible",
                "pending_review"
            )
            for r in results
        )

        if not ok:

            problems.append(
                "confirm without a matching eligible "
                "check_eligibility result"
            )

    # Check request IDs and unsupported claims

    if action.action in ("ask", "respond"):

        text = action.message

        real_requests = {
            r.get("request_id")
            for r in results
            if r.get("name") == "create_request"
            and r.get("ok")
        }

        for rid in REQUEST_ID_RE.findall(text):

            if rid not in real_requests:

                problems.append(
                    f"mentions {rid} which is not "
                    f"in any tool result"
                )

        if not real_requests and CLAIM_RE.search(text):

            problems.append(
                "claims an action was completed "
                "without a create_request result"
            )

    return problems


def normalise(text):

    text = ORDER_ID.sub(
        "ORD",
        text.lower()
    )

    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^a-z0-9 ]", "", text)
    ).strip()


def customer_texts_from_records(rows):

    texts = set()

    for rec in rows:

        for m in rec["prompt"]:

            if (
                m["role"] == "user"
                and m["content"].startswith(
                    "CUSTOMER_MESSAGE: "
                )
            ):

                content = json.loads(
                    m["content"][
                        len("CUSTOMER_MESSAGE: "):
                    ]
                )

                texts.add(
                    normalise(content["text"])
                )

    return texts


def customer_texts_from_cases(cases):

    return {
        normalise(step["say"])
        for case in cases
        for step in case["script"]
        if "say" in step
    }


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--train",
        default=str(PROCESSED / "train.jsonl")
    )

    ap.add_argument(
        "--val",
        default=str(PROCESSED / "val.jsonl")
    )

    ap.add_argument(
        "--dev",
        default=str(PROCESSED / "dev_generated.jsonl")
    )

    ap.add_argument(
        "--manual",
        nargs="*",
        default=[],
        help="Manual case files for leakage checking"
    )

    args = ap.parse_args()

    train = read_jsonl(args.train)
    val = read_jsonl(args.val)

    failures = 0

    # Step 1: Validate every SFT record

    print("\n--- Record validation ---")

    for name, rows in (
        ("train", train),
        ("val", val)
    ):

        bad = 0

        for rec in rows:

            problems = check_record(rec)

            if problems:

                bad += 1

                if bad <= 5:

                    print(
                        f"[{name}] {rec['id']}: {problems}"
                    )

        failures += bad

        print(
            f"{name}: {len(rows)} examples, "
            f"{bad} with problems"
        )

    # Step 2: Check duplicate record IDs

    print("\n--- Data leakage validation ---")

    ids = [
        r["id"]
        for r in train + val
    ]

    duplicate_ids = len(ids) - len(set(ids))

    print("Duplicate record IDs:", duplicate_ids)

    if duplicate_ids:
        failures += 1

    # Step 3: Check scenario-level leakage

    train_scenarios = {
        r["scenario_id"]
        for r in train
    }

    val_scenarios = {
        r["scenario_id"]
        for r in val
    }

    shared_scenarios = train_scenarios & val_scenarios

    print(
        "Shared scenario IDs:",
        len(shared_scenarios)
    )

    if shared_scenarios:
        failures += 1

    # Step 4: Check family-level leakage

    train_families = {
        r["family"]
        for r in train
    }

    val_families = {
        r["family"]
        for r in val
    }

    shared_families = train_families & val_families

    print(
        "Shared scenario families:",
        len(shared_families)
    )

    if shared_families:
        failures += 1

    # Step 5: Check duplicate prompt-completion records

    train_keys = {
        record_key(r)
        for r in train
    }

    val_keys = {
        record_key(r)
        for r in val
    }

    duplicate_train = len(train) - len(train_keys)
    duplicate_val = len(val) - len(val_keys)

    print(
        "Duplicate train records:",
        duplicate_train
    )

    print(
        "Duplicate val records:",
        duplicate_val
    )

    if duplicate_train:
        failures += 1

    if duplicate_val:
        failures += 1

    # Step 6: Check identical records crossing splits

    record_overlap = train_keys & val_keys

    print(
        "Train-validation overlap:",
        len(record_overlap)
    )

    if record_overlap:
        failures += 1

    # Step 7: Check evaluation customer text leakage

    print("\n--- Evaluation dataset validation ---")

    train_texts = customer_texts_from_records(train)

    eval_files = [
        ("dev", args.dev)
    ] + [
        ("manual", p)
        for p in args.manual
    ]

    for label, path in eval_files:

        if not Path(path).exists():

            print(
                f"{label}: {path} not found"
            )

            failures += 1

            continue

        cases = read_jsonl(path)

        overlap = (
            customer_texts_from_cases(cases)
            & train_texts
        )

        print(
            f"{label}: {len(cases)} cases, "
            f"{len(overlap)} customer sentences "
            f"also appear in train"
        )

        if overlap:

            for text in sorted(overlap)[:5]:

                print("   ", text)

            failures += 1

    # Step 8: Check order ID leakage

    train_ids = {
        m.upper().replace(" ", "-")
        for r in train
        for m in ORDER_ID.findall(
            json.dumps(r["prompt"])
        )
    }

    if Path(args.dev).exists():

        dev_ids = {
            m.upper()
            for m in ORDER_ID.findall(
                Path(args.dev).read_text(
                    encoding="utf-8"
                )
            )
        }

        shared_ids = train_ids & dev_ids

        print(
            f"dev: {len(shared_ids)} order IDs "
            f"shared with train"
        )

        if shared_ids:
            failures += 1

    # Step 9: Final validation result

    if failures == 0:

        print("\nOK - All dataset checks passed")

    else:

        print(
            f"\nFAILED - {failures} check(s) failed"
        )

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
