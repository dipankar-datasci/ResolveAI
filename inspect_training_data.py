import json
import random
from collections import defaultdict

random.seed(42)

with open(
    "data/processed/train.jsonl",
    encoding="utf-8"
) as f:
    records = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

groups = defaultdict(list)

for record in records:
    action = json.loads(record["completion"][0]["content"])
    groups[action["action"]].append(record)

for action_type, examples in groups.items():

    print("\n" + "=" * 70)
    print("ACTION TYPE:", action_type)
    print("TOTAL EXAMPLES:", len(examples))
    print("=" * 70)

    selected = random.sample(
        examples,
        min(2, len(examples))
    )

    for record in selected:

        print("\nScenario family:", record["family"])

        print("\nConversation:")

        for message in record["prompt"]:
            if message["role"] != "system":
                print(
                    message["role"],
                    ":",
                    message["content"]
                )

        print("\nExpected model output:")

        print(
            json.dumps(
                json.loads(record["completion"][0]["content"]),
                indent=2,
                ensure_ascii=False
            )
        )