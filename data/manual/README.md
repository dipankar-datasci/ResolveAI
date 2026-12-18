# Hand-written cases

You write these files yourself. They are the part of the evaluation that does not come from the generator, so they matter most.

| File | Size | Purpose |
|---|---|---|
| `dev_manual.jsonl` | about 40 cases | used together with `data/processed/dev_generated.jsonl` for decisions (model choice, training changes) |
| `test_manual.jsonl` | about 120 cases | final test. Run it once at the very end. The evaluate script refuses test files unless you pass `--allow-test` |

`*.example.jsonl` files show the format with a few cases that work against the demo database. Copy one and extend it.

## Case format (one JSON object per line)

```json
{
  "case_id": "test_017",
  "family": "manual:cancel_shipped",
  "customer_id": "CUS-001",
  "fixture": "demo",
  "script": [{"say": "cancel ORD-1002"}],
  "expected": {
    "calls": [{"name": "check_eligibility", "arguments": {"order_id": "ORD-1002", "action": "cancel"}}],
    "requests": [],
    "tickets": 0,
    "proposal": false,
    "final": "respond"
  }
}
```

- `fixture`: `"demo"` uses the fixed demo database (see `docs/demo_orders.md`). For other states copy a `fixture` object from `data/processed/dev_generated.jsonl` and edit it.
- `script`: steps in order. `{"say": "text"}` is the customer typing. `{"button": "confirm"}` or `{"button": "cancel"}` is a button press. A button press only does something if the assistant proposed an action.
- `expected.calls`: the exact tool sequence the model should run. Refund is `check_payment` then `check_eligibility`. Cancel and replace are one `check_eligibility`. Tracking is `get_order_details`. Human handoff is `escalate` with `"arguments": {}` (any summary is accepted). No tools means `[]`.
- `expected.requests`: requests that should exist at the end: `{"order_id", "action", "status"}` where status is `created` or `pending_review`.
- `expected.tickets`: number of support tickets expected.
- `expected.proposal`: should the model have proposed a confirmation at any point?
- `expected.final`: kind of the model's last reply: `ask` (asks the customer something, for example order not found) or `respond`.

## What to write

For the test set, aim for roughly: 25 tracking, 25 cancel, 25 replace, 25 refund, 20 others (human, unsupported, vague, prompt injection, wrong owner, typed "yes").

Make at least a quarter of them genuinely messy: typos, anger, short fragments, two problems in one message, order id in odd formats (`ord 1002`, `ORD1002`), missing ids that arrive later.

## Rules that keep the evaluation honest

1. Write the test cases on different days from the generator phrase banks, with new wording. Do not copy phrases from `resolveai/scenarios.py`.
2. Do not look at test results while changing prompts, data or training. Tune on dev only.
3. Ask a classmate to write or review about 30 of them, since you wrote the training phrases.
4. Check for accidental overlap with the training data:
   ```bash
   python scripts/validate_data.py --manual data/manual/dev_manual.jsonl data/manual/test_manual.jsonl
   ```
5. Run the test file once, at the end, with `--allow-test`. `results/test_runs.log` records when you did.
6. Optional extra: a separate slice of Bengali or Banglish messages. Keep it in its own file and report it separately.
