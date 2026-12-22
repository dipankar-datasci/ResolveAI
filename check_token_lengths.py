import json
from statistics import mean
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MAX_LENGTH = 1280

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True
)

for split in ["train", "val"]:

    path = f"data/processed/{split}.jsonl"

    with open(path, encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    lengths = []

    for record in records:

        messages = (
            record["prompt"] +
            record["completion"]
        )

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False
        )

        tokens = tokenizer(
            text,
            add_special_tokens=False
        )["input_ids"]

        lengths.append(len(tokens))

    over_limit = sum(
        length > MAX_LENGTH
        for length in lengths
    )

    print(f"\nDataset: {split}")
    print("Total records:", len(lengths))
    print("Minimum length:", min(lengths))
    print("Maximum length:", max(lengths))
    print("Average length:", round(mean(lengths), 2))
    print("Above maximum length:", over_limit)
    print("Retained records:", len(lengths) - over_limit)