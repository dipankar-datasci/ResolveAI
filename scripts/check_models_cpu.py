import json
from pathlib import Path
from transformers import AutoTokenizer

MODELS = [
    "Qwen/Qwen3-4B-Instruct-2507",
    "meta-llama/Llama-3.2-3B-Instruct",
    "google/gemma-3-4b-it",
]

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "data/processed/train.jsonl",
          encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

# Check representative examples and a long conversation.
samples = records[::max(1, len(records) // 10)][:10]
samples.append(max(records, key=lambda r: len(str(r["prompt"]))))

for model_id in MODELS:
    print("\n" + "=" * 60)
    print("Model:", model_id)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        print("Tokenizer loaded successfully")

        for record in samples:
            prompt = record["prompt"]
            completion = record["completion"]

            # Inference format
            tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True
            )

            # Training format
            tokenizer.apply_chat_template(
                prompt + completion,
                tokenize=False,
                add_generation_prompt=False
            )

        print("Inference template: PASSED")
        print("Training template: PASSED")

    except Exception as exc:
        print("FAILED:", type(exc).__name__)
        print(str(exc))

print("\nCPU compatibility check finished.")