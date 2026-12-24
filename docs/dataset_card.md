---
license: mit
language:
- en
task_categories:
- text-generation
tags:
- synthetic
- tool-calling
- customer-support
---

# ResolveAI synthetic data

Status: constructed and validated locally 18 December 2026; frozen v1 trained and evaluated 23–24 December 2026. No real customer data.

## Two kinds of data

1. **Business fixtures:** fictional customers, orders, products, stock and payments in a per-scenario SQLite database. They are runtime facts, not model weights or a static knowledge corpus.
2. **Learning and evaluation records:** customer messages, assistant JSON actions, verified tool results and expected workflow outcomes. The SFT data imitates the behaviour of a rule-based expert; evaluation cases contain independent expected action/state specifications.

## Files and observed local counts

| File | Size | Use |
|---|---:|---|
| train.jsonl | 3,696 | Training prompt/completion records, 1,304 conversations |
| val.jsonl | 471 | Validation prompt/completion records, 199 conversations |
| dev_generated.jsonl | 60 | Generated held-out family workflow cases |
| dev_manual.jsonl | 40 | Curated AI-assisted development cases |
| test_manual.jsonl | 120 | Curated AI-assisted sealed final cases; excluded from public release initially |
| few_shot.json | Check actual file | Worked examples for prompting baseline; verify taken only from training data |
| stats.json | Metadata | Counts, seed and scenario statistics |

Command: `python scripts/build_data.py --train-scenarios 1500 --seed 42`. The updated builder reported 231 removed train duplicates and 12 removed validation duplicates/overlaps. The actual scenario count differs slightly from the requested count (1,503 reported total); retain actual counts. Do not substitute the earlier builder.

Training actions: tool_call 1,525; respond 1,396; ask 164; confirm 611. Each SFT record contains a list of prompt messages and a one-message assistant completion; confirm messages only propose operations.

## Validation

The recorded updated validator passed record schema/grounding checks, ID, scenario family, duplicate and train/validation content-overlap tests. It found no customer-sentence overlap (using its normalization) between training and the 60 generated dev, 40 curated dev or 120 curated final cases. Generated dev order IDs did not overlap training order IDs. A separate check on the available dev/final files found no shared case IDs or normalized customer sentences. These checks do not rule out semantic leakage or shared templates; manual cases intentionally reuse some demo order fixtures.

The final set is held out from model selection and SFT. Its labels and phrases were constructed with AI assistance and should be described as curated synthetic cases, not independently human-authored cases. Independent reviewer validation has not been established. The final run is complete; any independent review now must be recorded separately and must not silently revise v1 scores.

## Use and limitations

Designed for fictional e-commerce order tracking, cancellation, replacement, refund and escalation. Policies match `configs/policies.yaml`. No external public customer-support datasets were needed. Limited language diversity, rule-expert bias, common scenario structure, and small sets limit generalization. English only; multilingual adaptation is out of scope.

When publishing data, upload an explicitly staged folder containing only the intended synthetic files. Do not accidentally upload the private final set, logs, tokens or local caches. Keep the final set and raw per-case traces private for this release; publish only aggregate and sanitized results.

The Qwen trainer retained all 3,696 train and 471 validation rows at max_length 1280. The final reported test workflow outcome is 109/120. The exact few-shot example provenance and semantic/template overlap were not independently re-audited in this documentation update.
