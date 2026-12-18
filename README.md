# ResolveAI — Intelligent Customer Service Resolution

ResolveAI is an end-to-end small-language-model fine-tuning and tool-calling project for a fictional e-commerce support system. It is designed to help resolve customer issues, not merely answer FAQs. A deterministic backend verifies every proposed action and keeps customer confirmation separate from model generation.

**Status (18 December 2026): CPU implementation and preparation verified; GPU benchmarking, QLoRA training and public deployment pending.** The working local demo currently uses a rule-based stand-in, not a trained LLM. No measured LLM performance or live deployment is claimed yet.

## What the application does

| Workflow | Business rule |
|---|---|
| Track an order | Only the signed-in demo customer can retrieve their own order. |
| Cancel an order | Order must be `confirmed` or `processing`; explicit button confirmation required. |
| Replace a damaged product | Delivered within 7 days inclusive and replacement stock available; confirmation required. |
| Refund | Duplicate charge or approved return, subject to payment and refund state; amounts above ₹5,000 require staff review. |
| Human handoff | Create a simulated support ticket when requested or appropriate. |

All orders, payments, dates, customers and requests are synthetic. The fixed fixture date is specified in `configs/policies.yaml`. No real payments are performed.

## Architecture

```mermaid
flowchart LR
    C[Customer] --> UI[Gradio UI]
    UI --> A[Agent and action validator]
    A <-->|Structured JSON| M[Rule stand-in or selected LLM]
    A --> T[Validated tools]
    T --> DB[(Session SQLite)]
    T --> P[Deterministic policies]
    A --> UI
    UI -->|Confirm button| W[Server eligibility recheck and one-time write]
    W --> DB
    W --> A
```

The model outputs one of four action types: `tool_call`, `ask`, `confirm` or `respond`. Read tools return verified business facts. The model can propose a write, but cannot directly call the protected `create_request` operation. A session-bound button event triggers the server-side recheck and write. Customer text such as “yes” is not authorization. The model receives the verified result and responds.

Example output (illustrative):

```json
{"action":"tool_call","name":"check_eligibility","arguments":{"order_id":"ORD-1001","action":"cancel"}}
```

The model learns intent, multi-turn context, action format, tool selection, arguments and evidence-grounded replies. Policy calculations and authorization remain in code; fine-tuning is not a security boundary.

## Data engineering

| Data | Count | Purpose |
|---|---:|---|
| Training records | 3,696 | SFT prompt/completion records |
| Validation records | 471 | Validation loss during SFT |
| Generated dev cases | 60 | Held-out scenario-family workflow evaluation |
| Curated manual dev cases | 40 | More varied workflow evaluation |
| Final held-out cases | 120 | Final evaluation only |

The training and validation records are from 1,304 and 199 conversations respectively, as reported by the updated builder. Each record targets one assistant turn, so the record count differs from the conversation count. The generator uses scripted customers and a rule-based expert to interact with real simulated tools. Business fixtures are separate from the resulting prompt/completion records. The manual sets are curated synthetic cases with AI assistance; they are not a sample of real customers or independently collected ground truth.

The updated local validation reported zero duplicate training/validation records, zero train–validation record overlap, zero shared train–validation scenario IDs/families, and no normalized customer-sentence overlap between training and the dev/final cases. These are specific checks, not proof of the absence of all semantic leakage. More details: [dataset card](docs/dataset_card.md).

Generated JSONL files are not committed by default. Keep the 120-case final test file outside public source control; transfer privately and do not use it to select a model or tune hyperparameters.

## Research and fine-tuning plan

1. Screen three instruction-tuned candidates, using the same 100-case development set, zero-shot prompts, 4-bit inference and generation settings.
2. Select one model using workflow success, critical safety review and practical efficiency. A gap of at most five percentage points is treated as a practical tie, not statistical equivalence.
3. Run a ten-step QLoRA smoke test; train only the selected model using supervised fine-tuning and completion-only loss.
4. Compare its original zero-shot result, few-shot prompting baseline and fine-tuned adapter on the same dev set.
5. Inspect failures, freeze the configuration and run the final 120-case held-out evaluation.
6. Publish the adapter and, if compatible and affordable, merged model; deploy the Gradio application using the verified trained checkpoint.

| Candidate | Nominal size | CPU template status | GPU screening |
|---|---:|---|---|
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4B | Passed | Pending |
| [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3B | Passed | Pending |
| [Gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | 4B | Passed | Pending |

There is no preselected winner. `configs/train.yaml` initially contains Qwen as a placeholder; every training and evaluation command must explicitly use the selected checkpoint. Gemma needs the text-only loader compatibility step in the run guide.

The project uses PEFT/QLoRA, not full fine-tuning, knowledge distillation, DPO or GRPO. These are unnecessary for this initial scope. The intended hardware is a college NVIDIA GPU with 24 GB VRAM, subject to verification.

## Verified results so far

Results observed in the local PowerShell runs:

| CPU check | Result |
|---|---|
| Dataset record validation | 3,696 train + 471 val, zero flagged records |
| Combined development rule baseline | 99/100 workflow successes (95% Wilson CI 95%–100%, rounded) |
| Tool selection / argument accuracy, rule baseline | 99/100 each |
| Final request state / confirmation proposal, rule baseline | 100/100 each |
| Strict JSON, rule baseline | 257/257 generations |
| Flagged false claims, rule baseline | 0/100 (heuristic) |
| Unit tests | 59/59 passed |
| CPU application smoke / UI manual checks | Passed |
| Three-model tokenizer / template check | Passed |
| Benchmark command dry run | Passed, no weights loaded |

The one rule-baseline failure was `manual:unrecognised_natural_language`. A useful future test is whether an LLM improves robustness to unfamiliar language. The rule baseline is not evidence of LLM accuracy: the expert also generated the SFT labels.

## LLM benchmark results (to be populated after GPU runs)

| Metric | Qwen | Llama | Gemma |
|---|---|---|---|
| Workflow success (k/n, 95% CI) | Pending | Pending | Pending |
| Tool selection | Pending | Pending | Pending |
| Argument accuracy | Pending | Pending | Pending |
| Strict JSON validity | Pending | Pending | Pending |
| Flagged false claims | Pending | Pending | Pending |
| Median generation latency (seconds) | Pending | Pending | Pending |

Once a model has been selected, add a second table for its zero-shot, few-shot and QLoRA variants, with separate dev and final-test results. Do not fill it with hypothetical numbers.

Workflow success requires correct ordered tool selection, arguments, request and ticket state, confirmation proposal, final action type, no detected false claim and no parse error. JSON validity is per generation; most other rates are per case. The false-claim detector is heuristic. Confidence intervals reflect sampling uncertainty under approximate independence; synthetic case families may be correlated. Median latency is per generation, not total user response time.

## Quick start (CPU, Windows PowerShell)

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests/ -q
python scripts/smoke_test.py
$env:RESOLVEAI_BACKEND = "rules"
python app.py
```

Open http://localhost:7860. Select demo customer CUS-001, ask to cancel ORD-1001, type “yes” and verify no request is created, then use Confirm. See [demo orders](docs/demo_orders.md) for more.

For Linux, activate using `source .venv/bin/activate` and set `export RESOLVEAI_BACKEND=rules`.

## College GPU execution — start here

**[Detailed step-by-step run guide](docs/RUN_GUIDE.md)** covers cloning, installing CUDA PyTorch, authenticating Hugging Face, preserving the dataset, checking Gemma compatibility, screening, selecting, training, evaluating, publishing and deploying. Follow it in order instead of running the original Qwen-default commands blindly.

## Project layout

```text
ResolveAI/
├── app.py                    # Gradio frontend
├── configs/                  # Business rules, QLoRA settings
├── resolveai/                # Agent, tools, policies, fixtures, expert, model backend
├── scripts/                  # Build, validate, benchmark, train, evaluate, publish
├── data/
│   ├── manual/               # Dev cases; private final cases restored locally
│   └── processed/            # Regenerable SFT/eval files
├── docs/                     # Run guide, architecture, cards, deployment
├── tests/                    # Automated tests
├── results/                  # Experiment reports (exclude held-out per-case outputs)
└── outputs/                  # Local adapters, checkpoint files and optional merged weights
```

## Release and deployment

- [Architecture](docs/architecture.md) · [Policies](docs/policies.md)
- [Model card draft](docs/model_card.md) · [Dataset card](docs/dataset_card.md)
- Deployment options are in the updated [run guide](docs/RUN_GUIDE.md). The original [deployment notes](docs/deployment.md) are secondary; hardware eligibility and costs must be checked before launching.
- GitHub, Hugging Face adapter / model, and live demo URLs will be added when actually available.

## Limitations

This is an English-language synthetic benchmark with limited business coverage; results do not establish production readiness. The demo customer selector is not real authentication. The rule expert and generator share assumptions; the curated evaluation cases may share author/AI biases. Reusing the dev set for selection and training decisions can cause development-set overfitting. No claim about fine-tuning improvement is made until comparisons are measured.

## License

The source-code repository is MIT. The selected foundation model and any released derivative are governed by their own applicable terms. Check the model's license, notices and naming rules before release.
