# ResolveAI — Intelligent Customer Service Resolution

ResolveAI is an end-to-end small-language-model fine-tuning and tool-calling project for a fictional e-commerce support system. It is designed to help resolve customer issues, not merely answer FAQs. A deterministic backend verifies every proposed action and keeps customer confirmation separate from model generation.

**Status (22 December 2026): CPU implementation and three-model GPU screening completed.** Qwen3-4B-Instruct-2507 is the provisionally selected candidate for QLoRA supervised fine-tuning. The working local demo uses a rule-based stand-in; fine-tuning, final-test evaluation, Hugging Face publication and public deployment are pending.

[Architecture](#architecture) · [Benchmark results](#base-model-selection-and-benchmark-results) · [Quick start](#quick-start-cpu-windows-powershell) · [GPU workflow](#college-gpu-execution--start-here)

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

- [x] Implement policy-checked tools, agent and Gradio demo.
- [x] Generate and validate the SFT corpus and development datasets.
- [x] Screen three instruction-tuned candidates on the same 100-case development benchmark.
- [x] Provisionally select a model using workflow success, safety checks and practical efficiency.
- [ ] Review failure traces and establish a few-shot prompting baseline.
- [ ] Run a short QLoRA smoke test and verify checkpoint/resume on the GPU.
- [ ] Train the selected model with supervised fine-tuning and completion-only loss.
- [ ] Compare the original model and adapted model on development data.
- [ ] Freeze the configuration and evaluate on the separate 120-case final test set.
- [ ] Publish the verified adapter on Hugging Face and deploy the Gradio application.

| Candidate | Nominal size | CPU template check | GPU screening |
|---|---:|---|---|
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4B | Passed | Completed; selected provisionally |
| [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3B | Passed | Completed |
| [Gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | 4B | Passed | Completed |

The project uses PEFT/QLoRA rather than full fine-tuning, knowledge distillation, DPO or GRPO. Those additional methods are outside the initial scope. The benchmark was completed on a college AMD Radeon PRO W7900 using PyTorch ROCm/HIP on Windows. NVIDIA CUDA is an alternative environment, not the hardware used for these benchmark results.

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

## Base model selection and benchmark results

### Experimental setup

| Setting | Value |
|---|---|
| Candidates | Three instruction-tuned foundation models, without ResolveAI adapters |
| Evaluation data | 60 generated dev cases + 40 curated manual dev cases |
| Total evaluations | 300 model-case workflows (100 per candidate) |
| Prompting | Zero-shot (0 worked examples) |
| Inference | 4-bit NF4, double quantization; greedy decoding, as configured in the project |
| Hardware | AMD Radeon PRO W7900 |
| Runtime | Windows, PyTorch ROCm/HIP |
| Final held-out test | 120 cases, not used in model selection |

### Measured zero-shot results

| Metric | Qwen3 4B | Llama 3.2 3B | Gemma 3 4B |
|---|---:|---:|---:|
| Workflow success ↑ | **22/100 (22.0%)** | 4/100 (4.0%) | 11/100 (11.0%) |
| Workflow success 95% CI | 15%–31% | 2%–10% | 6%–19% |
| Tool selection ↑ | **37.0%** | 7.0% | 15.0% |
| Argument accuracy ↑ | **37.0%** | 7.0% | 15.0% |
| Final state correct ↑ | **93.0%** | 83.0% | 89.0% |
| Proposal correct ↑ | **88.0%** | 80.0% | 65.0% |
| Flagged false claims ↓ | 7.0% | 4.0% | **2.0%** |
| Strict JSON validity ↑ | 166/225 (73.8%) | **117/129 (90.7%)** | 49/192 (25.5%) |
| Policy-rejected proposals ↓ (count) | 4 | **1** | 22 |
| Median generation latency ↓ | 1.425 s | **0.995 s** | 1.762 s |

Results are transcribed from completed terminal logs. The original reports are generated by the evaluator. Package versions and exact weight revision hashes were not captured in the supplied result logs.

### Selection rationale

**Selected candidate: `Qwen/Qwen3-4B-Instruct-2507`.**

Qwen achieved the highest observed workflow success, tool selection, argument accuracy, final-state accuracy and proposal accuracy. Its workflow success was 11 percentage points above Gemma and 18 points above Llama, exceeding the planned five-percentage-point practical tie margin.

Llama was faster and better at producing valid JSON, but rarely selected the correct tools. Gemma flagged fewer false claims but had lower workflow success and more policy-rejected proposals. Qwen still requires review of its false claims and unsafe proposals; this comparison is not a production readiness assessment.

The selection is an engineering decision based on the observed development benchmark, not evidence that Qwen is universally superior or that the Qwen–Gemma difference is statistically significant. Their marginal confidence intervals overlap. The low scores motivate failure analysis, but do not prove that synthetic data or model quality is the sole cause.

- [Detailed model-selection report](docs/model_selection.md)
- [Combined metrics CSV](results/model_selection/metrics.csv)
- [Qwen evaluation report](results/screen_qwen/report.md)
- [Llama evaluation report](results/screen_llama/report.md)
- [Gemma evaluation report](results/screen_gemma_local/report.md)

Workflow success requires correct ordered tool selection, arguments, request and ticket state, confirmation proposal, final action type, no detected false claim and no parse error. JSON validity is per generation; most other rates are per case. The false-claim detector is heuristic. A policy-rejected proposal is a blocked action, not necessarily an executed violation. Correct final database state alone does not establish a successful workflow: inaction can sometimes leave the state unchanged as expected. Confidence intervals reflect sampling uncertainty under approximate independence; synthetic case families may be correlated. Median latency measures one generation, not total response time.

### Before-versus-after fine-tuning

| Variant | Development workflow success | Final-test workflow success |
|---|---:|---:|
| Rule-based expert | 99/100 (99%) | Not measured |
| Qwen zero-shot | 22/100 (22%) | Not measured |
| Qwen few-shot | Pending | Pending |
| Qwen QLoRA SFT | Pending | Pending |

The rule expert generated the SFT labels, so its development result is a workflow-consistency baseline, not an independent assessment of natural language generalization. The final test set will remain separate until the model and experiment settings are frozen.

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

Read the [detailed run guide](docs/RUN_GUIDE.md) for general setup, data transfer, fine-tuning, publication and deployment. Its original CUDA setup and pre-screening instructions may differ from the completed AMD ROCm environment; the successful benchmark configuration and current status are recorded above.

### Reproduce the development screening

From the project root, with the working ROCm environment and model cache already configured:

```powershell
.\.venv-amd\Scripts\Activate.ps1

python -c "import torch; print(torch.__version__); print('HIP:', torch.version.hip); print('GPU:', torch.cuda.is_available())"

python scripts/evaluate.py --backend transformers --model-id Qwen/Qwen3-4B-Instruct-2507 --few-shot 0 --name screen_qwen --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl

python scripts/evaluate.py --backend transformers --model-id meta-llama/Llama-3.2-3B-Instruct --few-shot 0 --name screen_llama --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl

$gemma = "PATH_TO_LOCAL_GEMMA_3_4B_IT"
python scripts/evaluate.py --backend transformers --model-id $gemma --few-shot 0 --name screen_gemma_local --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl
```

The Gemma benchmark used a local copy of its full model checkpoint and a compatible conditional-generation loader. Replace the placeholder with the actual model directory. These commands assume the two development files are available. Use separate run names for new experiments to preserve the original reports. Enable Hugging Face offline mode only when all the required files are cached.

### Next: QLoRA

Review zero-shot failures and run the few-shot baseline first. Verify the checkpoint-enabled scripts are installed (the completed benchmark logs still resemble the original evaluator). Preserve `results/` and `outputs/` locally. After confirming the updated training script and GPU smoke test work, use the selected model explicitly and keep the smoke output separate from full training. The training run has not yet been performed.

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
├── docs/                     # Run guide, architecture, model selection, cards, deployment
├── tests/                    # Automated tests
├── results/                  # Experiment reports (exclude held-out per-case outputs)
│   ├── model_selection/     # Combined metrics CSV
│   ├── screen_qwen/         # Zero-shot development run
│   ├── screen_llama/        # Zero-shot development run
│   └── screen_gemma_local/  # Zero-shot development run
└── outputs/                  # Local adapters, checkpoint files and optional merged weights
```

## Release and deployment

- [Architecture](docs/architecture.md) · [Policies](docs/policies.md)
- [Model card draft](docs/model_card.md) · [Dataset card](docs/dataset_card.md)
- Deployment options are in the updated [run guide](docs/RUN_GUIDE.md). The original [deployment notes](docs/deployment.md) are secondary; hardware eligibility and costs must be checked before launching.
- [GitHub repository](https://github.com/dipankar-datasci/ResolveAI). Hugging Face adapter/model and public demo URLs will be added after successful publication and deployment.

## Limitations

This is an English-language synthetic benchmark with limited business coverage; results do not establish production readiness. The demo customer selector is not real authentication. The rule expert and generator share assumptions; the curated evaluation cases may share author/AI biases. Reusing the dev set for selection and training decisions can cause development-set overfitting. No claim about fine-tuning improvement is made until comparisons are measured. Quantization, chat-template implementation and generation settings can influence the model comparison; only three candidates and one development benchmark were tested.

## License

The source-code repository is MIT. The selected foundation model and any released derivative are governed by their own applicable terms. Check the model's license, notices and naming rules before release.
