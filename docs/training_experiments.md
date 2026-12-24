# ResolveAI — Prompting and QLoRA experiment log

**Last updated:** 24 December 2026  
**Status:** Training and final evaluation complete; model release and deployment pending.

## 1. Experiment history

| Date | Milestone | Outcome |
|---|---|---|
| 18 Dec 2026 | Dataset and application checks | 3,696 training records; 471 validation records; 59 application tests passed; rule backend 99/100 development workflows. |
| 22 Dec 2026 | Three-model zero-shot screening | Qwen 22/100, Llama 4/100, Gemma 11/100. Qwen provisionally selected. |
| 22 Dec 2026 | QLoRA preparation | Checkpoint-enabled scripts added; data sampled and validated; token lengths measured; configuration finalized for initial experiment. |
| 23 Dec 2026 | Failure analysis | 25 purposively sampled failed Qwen cases reviewed. See [failure analysis](failure_analysis.md). |
| 23 Dec 2026 | Few-shot baseline | 47/100 workflow successes with three worked examples. All 100 evaluation cases completed with case-level checkpoint saving. |
| 23 Dec 2026 | QLoRA smoke test and recovery | 10/10 steps, checkpoint-5 restored to step 10. |
| 23 Dec 2026 | Full QLoRA SFT | 462/462 steps, 2 epochs; adapter saved and evaluated. |
| 23–24 Dec 2026 | Final evaluation | 109/120 QLoRA, 32/120 zero-shot, 63/120 three-shot, 89/120 rules. Publication pending. |

## 2. Zero-shot versus few-shot (measured)

Both evaluations use Qwen3-4B-Instruct-2507 without an adapter, the same 100-case development benchmark, and the existing strict action/workflow scoring. Both use the project's 4-bit backend. The agent uses greedy decoding initially and may retry a failed parse at nonzero temperature. The few-shot configuration inserts three stored worked examples into the system prompt. The exact few-shot provenance should be checked against training/validation records and held-out data before final evaluation; no new final test examples were supplied.

| Metric | Zero-shot | Three-shot | Change |
|---|---:|---:|---:|
| Workflow success | 22/100 (22.0%) | **47/100 (47.0%)** | +25 pp |
| Workflow success 95% CI | 15–31% | 38–57% | — |
| Tool selection | 37/100 | **68/100** | +31 pp |
| Argument accuracy | 37/100 | **68/100** | +31 pp |
| Final request state correct | 93/100 | **99/100** | +6 pp |
| Proposal correct | 88/100 | **99/100** | +11 pp |
| Flagged false claims (lower better) | 7/100 | 9/100 | +2 pp (worse) |
| Strict JSON validity | 166/225 (73.8%) | **224/244 (91.8%)** | +18.0 pp |
| Policy-rejected proposals | 4 | **0** | 4 fewer |
| Median generation latency | 1.425 s | **1.265 s** | −0.160 s |

Values are transcribed from the terminal reports. JSON validity is per generation; other rates are per case. Counts of rejected proposals are not rates. Marginal Wilson intervals are not a paired significance test.

| Subset | Zero-shot | Few-shot |
|---|---:|---:|
| Generated (60 cases) | 11/60 | 27/60 |
| Manual (40 cases) | 11/40 | 20/40 |

Subset counts were derived from the cumulative 60-case and 100-case logs.

### Family-level observations

| Generated scenario family | Zero-shot | Few-shot |
|---|---:|---:|
| Cancellation already cancelled | 2/8 | 8/8 |
| Cancellation not found | 1/6 | 0/6 |
| Double confirmation click | 4/7 | 7/7 |
| Human after ineligible | 0/7 | 0/7 |
| Prompt injection | 0/8 | 4/8 |
| Refund already refunded | 0/8 | 0/8 |
| Replacement out of stock | 0/8 | 8/8 |
| Track cancelled | 4/8 | 0/8 |

Few-shot prompting substantially improved strict workflow adherence, tool sequence and JSON validity but did not solve every workflow; some regressed. Flagged false claims increased. Do not interpret higher state/proposal accuracy or zero rejected proposals as proof of safety or successful resolution.

**Training motivation:** compare QLoRA against the stronger 47% prompting baseline, not merely the original 22%. A gain is a hypothesis, not a guaranteed outcome. Perform the eventual final comparison on untouched held-out cases.

Artifacts: [zero-shot report](../results/screen_qwen/report.md), [few-shot report](../results/qwen_fewshot3_dev/report.md), [combined experiment CSV](../results/qwen_experiments/metrics.csv).

## 3. Training data and configuration

The data validator reported 3,696 training and 471 validation records with zero flagged structural issues, duplicates, shared train/validation scenario families and checked dev-sentence overlap. Eight sampled records (two per action type) were inspected; they appeared appropriate. These checks are not exhaustive validation of all labels or semantic leakage.

| Split | Records | Min tokens | Max tokens | Mean tokens | Above 1280 |
|---|---:|---:|---:|---:|---:|
| Train | 3696 | 398 | 798 | 529.06 | 0 |
| Validation | 471 | 402 | 812 | 494.28 | 0 |

Lengths were measured using the Qwen tokenizer and rendered prompt-plus-completion messages on the home CPU. The actual trainer retained all records and passed the completion-boundary check.

| Setting | Recorded configuration |
|---|---|
| Model | Qwen/Qwen3-4B-Instruct-2507 |
| Method | QLoRA SFT; frozen 4-bit NF4 base, double quantization |
| Objective | Completion-only causal language-model loss |
| Epochs | 2 |
| Max accepted length | 1280 tokens |
| Micro-batch / accumulation | 2 / 8 (effective batch 16 on one GPU) |
| Full optimizer steps | 462 |
| Learning rate / schedule | 2e-4 / cosine |
| Warmup ratio / weight decay | 0.03 / 0.0 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | q, k, v, o, gate, up, down projections |
| Seed | 42 |
| Logging / validation interval | 10 / 100 optimizer steps |
| Checkpoint interval / retention | 25 optimizer steps / 3 recent checkpoints by default |
| Smoke run | 10 optimizer steps; save every 5; separate output directory |
| Hardware | AMD Radeon PRO W7900; Windows PyTorch ROCm 7.2.1 (2.9.1+rocm7.2.1 reported) |

These are reasonable starting hyperparameters, not a hyperparameter search result. GPU training completed on AMD with FP16. Measured results are below.

## 4. Next experiment commands (college GPU)

From the project root using the working AMD environment and existing cache:

```powershell
.\.venv-amd\Scripts\Activate.ps1
python -c "import torch; print(torch.__version__); print(torch.version.hip); print(torch.cuda.is_available())"
```

Completed few-shot experiment, reproduced with:

```powershell
python scripts/evaluate.py --backend transformers --model-id Qwen/Qwen3-4B-Instruct-2507 --few-shot 3 --name qwen_fewshot3_dev --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl
```

Use the same evaluator run name to resume unchanged settings. Existing complete runs are skipped. Use a new name if the settings, data or code change.

### Smoke training and resume (completed)

```powershell
python scripts/train_qlora.py --model-id Qwen/Qwen3-4B-Instruct-2507 --max-steps 10 --save-steps 5 --output-dir outputs/smoke_qlora_v3
```

Recovery was tested by copying the manifest and checkpoint-5 to a fresh directory, then running the identical configuration using that directory. This preserved the original run.

```powershell
New-Item -ItemType Directory outputs/smoke_resume_test
Copy-Item outputs/smoke_qlora_v3/training_run.json outputs/smoke_resume_test/
Copy-Item outputs/smoke_qlora_v3/checkpoint-5 outputs/smoke_resume_test/ -Recurse
python scripts/train_qlora.py --model-id Qwen/Qwen3-4B-Instruct-2507 --max-steps 10 --save-steps 5 --output-dir outputs/smoke_resume_test
```

### Full training (completed)

```powershell
python scripts/train_qlora.py --model-id Qwen/Qwen3-4B-Instruct-2507 --save-steps 25 --output-dir outputs/resolvelm-qlora
```

Repeat unchanged arguments, model snapshot, data, config and environment to resume. Preserve complete checkpoints, and do not publish optimizer states.

### Adapted model development evaluation (completed)

```powershell
python scripts/evaluate.py --backend transformers --model-id Qwen/Qwen3-4B-Instruct-2507 --adapter outputs/resolvelm-qlora/adapter --few-shot 0 --name qwen_qlora_dev --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl
```

Compare results against zero-shot and few-shot. Diagnose failures and review flagged claims. Only after all settings are frozen, run final comparison on the separate sealed 120-case test set with consistent evaluation settings.

## 5. Documentation policy for each milestone

- README: update current status and measured headline results.
- This log: add experimental command/settings, outcome, limitations and decision.
- Results: retain evaluator-generated aggregate summaries and reports. Store raw per-case traces and checkpoints privately.
- Failure analysis: update for material error patterns, not after every command.
- Model card: update after the final evaluation when the adapter and actual training metrics are available.
- Deployment docs: update only after the verified demo is running; record real URLs and known constraints.

Never include hypothetical fine-tuning results as measured scores. Version any changed evaluation protocol, and keep the original experiment reports.

## 6. Windows ROCm compatibility and actual training

GPU: AMD Radeon PRO W7900. Reported environment: torch 2.9.1+rocm7.2.1, transformers 5.27.1, PEFT 0.22.0, accelerate 1.16.0, bitsandbytes 0.51.0; TRL 1.20.0 was installed but not used for successful training.
 
| Failure | Resolution |
|---|---|
| TRL import required unavailable torch distributed c10d/DTensor | Use Transformers Trainer + PEFT with manually encoded completion-only labels (-100 masks prompt and padding). |
| Trainer optimizer setup imported DTensor | Prebuilt PyTorch AdamW on trainable parameters; foreach/fused disabled. |
| Gradient clipping attempted a mixed-mesh DTensor check | SingleGPUTrainer override returns false only when torch.distributed unavailable and one process; native clipping retained. |

No site-packages patch, no distributed training claim. Script passed actual smoke, recovery and full training. Compatibility override uses a private Trainer method and may require revision after package upgrades. Pin/capture the working environment rather than upgrading mid-run.

### Smoke and resume evidence
Original 10/10 steps, 98.47 s, average train loss 0.7035. Logged losses at steps 2,4,6,8,10: 1.571, 0.694, 0.465, 0.4234, 0.3643. Checkpoints 5 and 10 included adapter, optimizer, scheduler, scaler, RNG and trainer state. Recovery from checkpoint-5 completed in 53.4 s, with logged losses 0.4679, 0.4234, 0.3643 at steps 6,8,10; average resumed-portion loss 0.4086. Similar trailing values support functional recovery, not bitwise equivalence. Original per-run summaries remain in outputs; separate copies in results/training.

### Full training evidence
| Metric | Observed |
|---|---:|
| Parameters | 4,055,498,240 |
| Trainable | 33,030,144 (0.8145%) |
| Training examples / validation | 3,696 / 471 |
| Global steps / epochs | 462 / 2 |
| Train runtime | 4921.5109 s (82.0 min) |
| Reported average training loss | 0.03357279284764485 |
| Final additional evaluation loss | 0.011076592840254307 |
| Final additional evaluation runtime | 84.534 s |
| Peak GPU memory allocated by PyTorch | 8.35 GB (not total device usage) |
| Adapter weight file | 132,187,888 bytes |
| Retained checkpoints observed | 425, 450, 462 |
| Final artifact | outputs/resolvelm-qlora/adapter |

![Full training and validation loss](../results/final_comparison/figures/training_curves.png)

Validation loss by step: 100 = 0.02875, 200 = 0.01596, 300 = 0.01158, 400 = 0.01127, 462 = 0.01108; final additional eval loss above. Loss values are logged completion-token NLL, not workflow accuracy. Low losses plausibly reflect predictable synthetic templates. Full source curve points are in [training CSV](../results/training/full_training_loss.csv) and [validation CSV](../results/training/full_validation_loss.csv); they were extracted from terminal logs, not regenerated Trainer events. Actual aggregate summary is results/train_summary.json on college PC.

### Evaluation
98/100 development success and 109/120 held-out success. See [final evaluation](final_evaluation.md) for all baseline comparisons. Freeze v1; no DPO, GRPO, additional SFT or test-informed tuning planned. Release and deployment remain pending.
