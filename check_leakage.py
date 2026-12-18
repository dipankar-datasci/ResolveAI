import json

def load_data(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

train = load_data("data/processed/train.jsonl")
val = load_data("data/processed/val.jsonl")

def record_key(record):
    return json.dumps(
        [record["prompt"], record["completion"]],
        sort_keys=True
    )

train_keys = {record_key(r) for r in train}
val_keys = {record_key(r) for r in val}

print("Training records:", len(train))
print("Unique training records:", len(train_keys))
print("Duplicate records:", len(train) - len(train_keys))
print("Train-validation overlap:", len(train_keys & val_keys))

train_families = {r["family"] for r in train}
val_families = {r["family"] for r in val}

print("Shared scenario families:",
      len(train_families & val_families))