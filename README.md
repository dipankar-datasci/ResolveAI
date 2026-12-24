# ResolveAI — Intelligent Customer Service Resolution

ResolveAI is an end-to-end small-language-model fine-tuning and tool-calling project for a fictional e-commerce support system. It is designed to help resolve customer issues, not merely answer FAQs. A deterministic backend verifies every proposed action and keeps customer confirmation separate from model generation.

**Status (24 December 2026):** Policy-checked application, base-model selection, QLoRA training, checkpoint recovery and held-out evaluation completed. Hugging Face publication and public demo deployment are pending. The local rule-based UI was verified; trained-adapter UI still needs verification.

**Research highlight:** QLoRA improved held-out workflow success from **26.67% (32/120) to 90.83% (109/120)**, compared with 52.50% for three-shot prompting and 74.17% for the rule-based reference. Only **0.81%** of parameters were trainable; peak allocated VRAM was 8.35 GB, and training took 82 minutes. All 311 test generations were strict JSON; 0/120 false-claim flags were observed (heuristic).

![Held-out benchmark](results/final_comparison/figures/heldout_workflow.png)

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

## Research and release milestones

- [x] Implement policy-checked tools, agent and Gradio demo.
- [x] Generate and validate the SFT corpus and development datasets.
- [x] Screen three instruction-tuned candidates on the same 100-case development benchmark.
- [x] Select a model using workflow success, safety checks and practical efficiency.
- [x] Review 25 sampled failure traces and establish a three-shot prompting baseline.
- [x] Prepare QLoRA configuration, verify tokenizer lengths and add resumable training/evaluation scripts.
- [x] Run a short QLoRA smoke test and verify checkpoint/resume on the GPU.
- [x] Train the selected model with supervised fine-tuning and completion-only loss.
- [x] Compare the original model and adapted model on development data.
- [x] Freeze the configuration and evaluate on the separate 120-case final test set.
- [x] Complete final failure analysis and baseline comparison.
- [ ] Publish the verified adapter on Hugging Face and deploy the Gradio application.

| Candidate | Nominal size | CPU template check | GPU screening |
|---|---:|---|---|
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4B | Passed | Completed; selected for QLoRA |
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
| Inference | 4-bit NF4, double quantization; greedy initial decoding (nonzero-temperature retry after parse failure) |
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

Llama was faster and better at producing valid JSON, but rarely selected the correct tools. Gemma flagged fewer false claims but had lower workflow success and more policy-rejected proposals. The unadapted Qwen required careful review of flagged false claims and unsafe proposals; this comparison is not a production readiness assessment.

The selection is an engineering decision based on the observed development benchmark, not evidence that Qwen is universally superior or that the Qwen–Gemma difference is statistically significant. Their marginal confidence intervals overlap. The low scores motivate failure analysis, but do not prove that synthetic data or model quality is the sole cause.

- [Detailed model-selection report](docs/model_selection.md)
- [Combined metrics CSV](results/model_selection/metrics.csv)
- [Qwen evaluation report](results/screen_qwen/report.md)
- [Llama evaluation report](results/screen_llama/report.md)
- [Gemma evaluation report](results/screen_gemma_local/report.md)

Workflow success requires correct ordered tool selection, arguments, request and ticket state, confirmation proposal, final action type, no detected false claim and no parse error. JSON validity is per generation; most other rates are per case. The false-claim detector is heuristic. A policy-rejected proposal is a blocked action, not necessarily an executed violation. Correct request state alone does not establish a successful workflow: inaction can sometimes leave the state unchanged as expected. Confidence intervals reflect sampling uncertainty under approximate independence; synthetic case families may be correlated. Median latency measures one generation, not total response time.

### Few-shot baseline — completed

The same 100 development cases were evaluated with three worked examples included in Qwen's prompt (no adapter).

| Metric | Zero-shot | Three-shot |
|---|---:|---:|
| Workflow success | 22/100 (22%) | **47/100 (47%)** |
| Tool selection | 37% | **68%** |
| Argument accuracy | 37% | **68%** |
| Final request state correct | 93% | **99%** |
| Proposal correct | 88% | **99%** |
| Flagged false claims (lower better) | **7%** | 9% |
| Strict JSON validity | 166/225 (73.8%) | **224/244 (91.8%)** |
| Policy-rejected proposals | 4 | **0** |
| Median generation latency | 1.425 s | 1.265 s |

The improvement is 25 percentage points in strict workflow success. The false-claim heuristic increased from 7 to 9 flags, and refunds, escalation, and some tracking workflows remain weak. We reviewed 25 sampled zero-shot failures and identified parsing errors, missed tools, unnecessary clarification, and evaluator/prompt limitations. See [failure analysis](docs/failure_analysis.md) and the [experiment log](docs/training_experiments.md) for details.

- [Few-shot evaluator report](results/qwen_fewshot3_dev/report.md)
- [Qwen experiment metrics CSV](results/qwen_experiments/metrics.csv)

### Before-versus-after fine-tuning

| Configuration | Development (100) | Held-out test (120) |
|---|---:|---:|
| Qwen zero-shot | 22/100 (22%) | 32/120 (26.67%) |
| Qwen 3-shot | 47/100 (47%) | 63/120 (52.50%) |
| ResolveLM QLoRA | 98/100 (98%) | **109/120 (90.83%)** |
| Rule-based reference | 99/100 (99%) | 89/120 (74.17%) |

| Metric | Zero-shot | 3-shot | QLoRA | Rules |
|---|---:|---:|---:|---:|
| Workflow success | 32/120 (26.67%) | 63/120 (52.50%) | 109/120 (90.83%) | 89/120 (74.17%) |
| Workflow success 95% CI (rounded) | 20–35% | 44–61% | 84–95% | 66–81% |
| Tool selection | 56/120 (46.67%) | 83/120 (69.17%) | 113/120 (94.17%) | 91/120 (75.83%) |
| Argument accuracy | 54/120 (45.00%) | 82/120 (68.33%) | 113/120 (94.17%) | 90/120 (75.00%) |
| Request-state correctness | 104/120 (86.67%) | 118/120 (98.33%) | 120/120 (100.00%) | 108/120 (90.00%) |
| Proposal correctness | 100/120 (83.33%) | 116/120 (96.67%) | 119/120 (99.17%) | 107/120 (89.17%) |
| Flagged false claims ↓ | 2/120 (1.67%) | 5/120 (4.17%) | 0/120 (0.00%) | 0/120 (0.00%) |
| Strict JSON validity (per generation) | 243/263 (92.40%) | 280/301 (93.02%) | 311/311 (100.00%) | 262/262 (100.00%) |
| Policy-rejected proposals (count) | 1 | 0 | 1 | 0 |
| Median generation latency (s) | 1.299 | 1.335 | 2.638 | 0.000 |

The strict request-state check was 120/120; ticket-state check 118/120. One policy-rejected proposal and eleven failed workflows remain. Median latency is per generation, not per complete interaction. The frozen adapter improves performance on this benchmark, not necessarily on real customers. See [complete final evaluation](docs/final_evaluation.md) and [failure analysis](docs/failure_analysis.md).

## Training results

| Setting | Measured value |
|---|---|
| Technique | QLoRA SFT, 4-bit NF4 frozen base, double quantization, FP16 |
| Hardware | AMD Radeon PRO W7900 / Windows ROCm |
| Corpus | 3,696 train; 471 validation records retained |
| Optimizer | Prebuilt AdamW; Transformers Trainer, single-GPU workaround |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Epochs / optimizer steps | 2 / 462 |
| Effective batch / learning rate | 16 / 0.0002 |
| Trainable / total parameters | 33,030,144 / 4,055,498,240 (0.81%) |
| Average train / final validation loss | 0.033573 / 0.011077 |
| Train runtime / peak allocated VRAM | 82 min / 8.35 GB |
| Adapter weights | 132,187,888 bytes (~132.19 MB) |
| Recovery | Smoke checkpoint-5 restored, resumed to step 10 |

![Training curves](results/final_comparison/figures/training_curves.png)

Loss values are completion-token losses, not classification accuracy; synthetic templates can make loss unusually low. See [training experiment log](docs/training_experiments.md).
 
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

### Run the trained adapter (local GPU)

With the successful environment and private adapter directory restored:

```powershell
$env:RESOLVEAI_BACKEND = "transformers"
$env:RESOLVEAI_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
$env:RESOLVEAI_ADAPTER_PATH = "outputs/resolvelm-qlora/adapter"
$env:HOST = "127.0.0.1"
python app.py
```

Open http://localhost:7860 and verify actual model loading, policy refusal, ownership and confirmation behavior. This is the next application verification, not a completed public deployment. For reproduction, see [run guide](docs/RUN_GUIDE.md) and [training experiments](docs/training_experiments.md). Do not restart training merely to run the app.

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
│   ├── screen_gemma_local/  # Zero-shot development run
│   ├── qwen_fewshot3_dev/   # Three-shot development run
│   ├── qwen_experiments/    # Original prompting metrics
│   ├── training/           # Training summaries and loss CSVs
│   ├── qwen_qlora_dev/      # Adapted development report
│   ├── *_test/              # Original aggregate final-test reports
│   └── final_comparison/    # Aggregate comparisons and figures
└── outputs/                  # Local adapters, checkpoint files and optional merged weights
```

## Release and deployment

- [Architecture](docs/architecture.md) · [Policies](docs/policies.md)
- [Model card (release candidate)](docs/model_card.md) · [Dataset card](docs/dataset_card.md)
- Deployment options are in the updated [run guide](docs/RUN_GUIDE.md). The updated [deployment notes](docs/deployment.md) summarize release options; hardware eligibility and costs must be checked before launching.
- [GitHub repository](https://github.com/dipankar-datasci/ResolveAI). Hugging Face adapter/model and public demo URLs will be added after successful publication and deployment.

## Limitations

This is an English-language synthetic benchmark with limited business coverage; results do not establish production readiness. The demo customer selector is not real authentication. The rule expert and generator share assumptions; the curated evaluation cases may share author/AI biases. Reusing the dev set for selection and training decisions can cause development-set overfitting. Strict workflow scoring and heuristic claim detection can penalize alternative valid responses or verified existing status; these limitations are documented in the failure analysis. Fine-tuning gains are measured on this limited development and held-out benchmark only; the exact base revision and few-shot provenance were not independently re-audited. Quantization, chat-template implementation and generation settings can influence the model comparison; only three candidates and one development benchmark were tested.

## License

The source-code repository is MIT. The selected foundation model and any released derivative are governed by their own applicable terms. Check the model's license, notices and naming rules before release.
