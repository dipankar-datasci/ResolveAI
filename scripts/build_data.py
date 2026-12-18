
"""Generate the synthetic dataset.

    python scripts/build_data.py --train-scenarios 1500 --seed 42
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resolveai import scenarios
from resolveai.agent import Agent, run_script
from resolveai.evaluation import run_case
from resolveai.inference import RecordingBackend, RuleBackend
from resolveai.seed_db import build_fixture_db


OUT = Path(__file__).resolve().parent.parent / "data" / "processed"

FEW_SHOT_FAMILIES = [
    "track_shipped",
    "cancel_eligible",
    "refund_no_basis",
    "replace_missing_id",
    "unsupported"
]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def conversation_records(scenario):
    """Generate one SFT record per assistant turn."""

    backend = RecordingBackend(
        RuleBackend(
            rng=random.Random(scenario["scenario_id"])
        )
    )

    agent = Agent(backend)

    session = agent.start_session(
        build_fixture_db(scenario["fixture"]),
        scenario["customer_id"]
    )

    run_script(agent, session, scenario["script"])

    records = []

    for n, rec in enumerate(backend.records):
        records.append({
            "id": f"{scenario['scenario_id']}-{n}",
            "scenario_id": scenario["scenario_id"],
            "family": scenario["family"],
            "prompt": rec["prompt"],
            "completion": [
                {
                    "role": "assistant",
                    "content": rec["completion"]
                }
            ],
        })

    return records, session.history


def deduplicate(rows, seen):
    """Remove identical prompt-completion pairs."""

    unique = []

    for row in rows:
        key = json.dumps(
            [row["prompt"], row["completion"]],
            sort_keys=True
        )

        if key not in seen:
            unique.append(row)
            seen.add(key)

    return unique


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--train-scenarios",
        type=int,
        default=1500
    )

    ap.add_argument(
        "--val-fraction",
        type=float,
        default=0.1
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    # Step 1: Generate synthetic scenarios

    train_scenarios = scenarios.generate(
        "train",
        args.train_scenarios,
        seed=args.seed
    )

    dev_scenarios = scenarios.generate(
        "dev",
        seed=args.seed
    )

    # Step 2: Verify the expected business workflows

    checker = Agent(RuleBackend())

    for s in train_scenarios + dev_scenarios:

        s["case_id"] = s["scenario_id"]

        result = run_case(checker, s)

        if not result["success"]:
            raise SystemExit(
                f"Expert failed scenario "
                f"{s['scenario_id']} "
                f"({s['family']}): "
                f"{result['replies']}"
            )

    # Step 3: Split by complete scenario families

    rng = random.Random(args.seed)

    family_counts = Counter(
        s["family"] for s in train_scenarios
    )

    # Preserve important workflows in training
    protected = set(FEW_SHOT_FAMILIES) | {
        "refund_high_value",
        "vague_complaint",
        "human_request",
        "injection",
        "cancel_typed_yes",
        "cancel_button_cancel"
    }

    families = sorted(
        set(family_counts) - protected
    )

    rng.shuffle(families)

    val_families = set()

    target = int(
        len(train_scenarios) * args.val_fraction
    )

    count = 0

    for family in families:

        if count >= target:
            break

        val_families.add(family)

        count += family_counts[family]

    val_ids = {
        s["scenario_id"]
        for s in train_scenarios
        if s["family"] in val_families
    }

    # Step 4: Generate SFT prompt-completion records

    train_rows = []
    val_rows = []
    few_shot = {}

    for s in train_scenarios:

        records, history = conversation_records(s)

        if s["scenario_id"] in val_ids:

            val_rows.extend(records)

        else:

            train_rows.extend(records)

            # Few-shot examples come only from training
            if (
                s["family"] in FEW_SHOT_FAMILIES
                and s["family"] not in few_shot
            ):
                few_shot[s["family"]] = history

    # Step 5: Remove duplicate records

    original_train_count = len(train_rows)
    original_val_count = len(val_rows)

    seen = set()

    train_rows = deduplicate(train_rows, seen)
    val_rows = deduplicate(val_rows, seen)

    removed_train = original_train_count - len(train_rows)
    removed_val = original_val_count - len(val_rows)

    # Step 6: Prepare generated development benchmark

    dev_cases = [
        {
            k: v
            for k, v in s.items()
            if k != "split"
        }
        for s in dev_scenarios
    ]

    # Step 7: Save datasets

    write_jsonl(
        OUT / "train.jsonl",
        train_rows
    )

    write_jsonl(
        OUT / "val.jsonl",
        val_rows
    )

    write_jsonl(
        OUT / "dev_generated.jsonl",
        dev_cases
    )

    with open(
        OUT / "few_shot.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            [
                few_shot[name]
                for name in FEW_SHOT_FAMILIES
                if name in few_shot
            ],
            f,
            ensure_ascii=False,
            indent=2
        )

    # Step 8: Calculate dataset statistics

    stats = {

        "seed": args.seed,

        "train_scenarios":
            len(train_scenarios) - len(val_ids),

        "val_scenarios":
            len(val_ids),

        "train_examples":
            len(train_rows),

        "val_examples":
            len(val_rows),

        "removed_train_duplicates":
            removed_train,

        "removed_val_duplicates_or_overlaps":
            removed_val,

        "dev_cases":
            len(dev_cases),

        "train_family_counts": dict(
            Counter(
                s["family"]
                for s in train_scenarios
                if s["scenario_id"] not in val_ids
            )
        ),

        "val_family_counts": dict(
            Counter(
                s["family"]
                for s in train_scenarios
                if s["scenario_id"] in val_ids
            )
        ),

        "dev_family_counts": dict(
            Counter(
                s["family"]
                for s in dev_scenarios
            )
        ),

        "completion_actions": dict(
            Counter(
                json.loads(
                    r["completion"][0]["content"]
                )["action"]
                for r in train_rows
            )
        ),
    }

    with open(
        OUT / "stats.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(stats, f, indent=2)

    # Step 9: Display generation results

    print(
        f"train: {len(train_rows)} examples "
        f"from {stats['train_scenarios']} conversations"
    )

    print(
        f"val: {len(val_rows)} examples "
        f"from {stats['val_scenarios']} conversations"
    )

    print(
        f"dev: {len(dev_cases)} generated cases "
        f"(add your own in data/manual/)"
    )

    print("Removed train duplicates:", removed_train)

    print(
        "Removed val duplicates/overlaps:",
        removed_val
    )

    print(
        "Actions in training targets:",
        stats["completion_actions"]
    )


if __name__ == "__main__":
    main()
