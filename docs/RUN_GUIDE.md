# ResolveAI — College GPU run guide (A to Z)

**24 December 2026 update:** training and all v1 benchmarks completed on Windows AMD ROCm. Start at step 15 to verify the trained adapter, then publish and deploy. Steps 0–14 are reproduction/history, not tasks to repeat. Current results: [final evaluation](final_evaluation.md). No public model or demo URL yet.

**Version:** 24 December 2026 (reproduction guide with completed experiment history). Work from the repository root in one activated environment. Qwen was selected from the measured screening, not assumed before it.

Your objective: compare three models, select one, train it using QLoRA SFT on the available GPU (actual run: AMD Radeon PRO W7900), compare it with prompting baselines, evaluate on the held-out set, upload weights to Hugging Face, and deploy one working demo. No distillation, DPO, GRPO, React rebuild, or multi-model fine-tuning is required.

## 0. Before leaving home

Already verified locally:

- [x] 3,696 SFT records and 471 validation records; updated leakage checks pass.
- [x] 60 generated + 40 curated dev cases; 120 curated final cases prepared.
- [x] Combined dev rule baseline: 99/100.
- [x] 59 pytest tests, CPU smoke test and manual app verification.
- [x] All 3 tokenizer/inference-template/training-template checks, and benchmark dry run.
- [x] GPU model loading and screening.
- [x] Training, recovery and measured LLM evaluation.
- [ ] Model publication and live deployment.

Before pushing:

1. Replace only the files in the final documentation update after review. Keep your updated `app.py`, `scripts/build_data.py`, `scripts/validate_data.py`, `scripts/check_models_cpu.py`, `scripts/benchmark_models.py`, `resolveai/inference.py`, plus `check_leakage.py` and `data/manual/dev_manual.jsonl`.
2. Back up the exact generated data and private test file, ideally to an approved personal drive, not a public repository. This lets you restore exactly what passed validation instead of relying on regeneration.
3. Save the genuine CPU reports in your private repository, excluding secrets and any final-test per-case data/results. The final set has now been scored by all four frozen configurations; keep the private case-level evidence.
4. Update `.gitignore` (preserve existing entries):

```gitignore
.venv/
venv/
__pycache__/
*.pyc
.pytest_cache/
.env
.env.*
!.env.example
*.pem
*.key
outputs/
third_party/
*.safetensors
*.gguf
data/processed/*.jsonl
data/processed/few_shot.json
data/manual/test_manual.jsonl
results/final_*/
results/test_runs.log
.cache/
huggingface_cache/
```

If a file was ever tracked, adding it to .gitignore does not untrack it. Review staged changes; never commit a live token or the final case file. If a secret was previously committed, revoke it and handle the history before sharing.

Create a private GitHub repository named ResolveAI (empty, without a generated README). Use your real GitHub username in the URL, not the example below.

```powershell
git status
# Only if not already a Git repository:
git init
git add .
git status
git diff --cached --stat
git commit -m "Complete CPU preparation and GPU run documentation"
git branch -M main
git remote -v
# Only if origin does not already exist:
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/ResolveAI.git
git push -u origin main
```

If origin already exists, verify it points to the intended private repo before pushing. Do not change an existing remote blindly. Authenticate through the Git credential prompt. Check the GitHub file listing. Do not publish final test rows or token files. Take the data backup with you separately. If the repo is already populated, commit only intended changes instead of reinitializing.

**Gate:** your private repo has the latest updated scripts and can be cloned; private dataset backup is accessible to you.

---

## 1. College computer: verify hardware and clone

Open PowerShell on Windows or a terminal on Linux (commands below are common unless labelled).

```bash
nvidia-smi
python --version
git --version
```

Record GPU name, total and free VRAM, driver version, OS, available RAM and disk. You expect 24 GB VRAM, but check free memory: another user's process may be consuming it. Ask the administrator if drivers, access, quotas or permission are missing. Do not kill other users' processes. Aim for at least 40–60 GB free disk as a working allowance; actual model cache + merged/quantized files may need more.

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/ResolveAI.git
cd ResolveAI
python -m venv .venv
```

If you already have the clone, use `git status` and `git pull` instead. Python 3.11 is a conservative first choice; 3.12 may also work with the selected packages. Use only a Python version supported by your installed GPU wheels.

**Windows:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux:**

```bash
source .venv/bin/activate
```

Confirm the environment:

```bash
python -c "import sys; print(sys.executable)"
python -m pip install --upgrade pip
```

The executable should point into .venv. Do not install into the college shared base Python.

## 2. Install CUDA-enabled PyTorch and training packages

Go to https://pytorch.org/get-started/locally/ and choose your actual OS, Pip, Python and a CUDA build supported by the driver. Copy the install command from there; do not blindly install a CPU build or assume CUDA 12.x is appropriate merely because `nvidia-smi` prints a CUDA version.

After installing the CUDA PyTorch wheel:

```bash
python -m pip install -r requirements-train.txt
python -m pip check
python -c "import torch; print('Torch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0)); print('VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory/1024**3,2)); print('BF16 supported:', torch.cuda.is_bf16_supported()); print(torch.ones(2,device='cuda'))"
python -c "import transformers, peft, trl, bitsandbytes, datasets, accelerate; print('transformers:',transformers.__version__,'peft:',peft.__version__,'trl:',trl.__version__,'bitsandbytes:',bitsandbytes.__version__)"
```

The requirements file uses minimum versions, not a tested lockfile. Treat the smoke tests as the compatibility gate. If the libraries fail to import or cannot work together, inspect the actual error rather than repeatedly upgrading everything. Consult the matching documentation version and record the working versions. Do not start full training until the smokes pass.

For Gemma's original multimodal checkpoint loader, the library may require extra vision-related imports; the text-only loader described below reduces that complexity. If an import requires torchvision, install the version matched to your PyTorch wheel from the official selector.

**Gate:** CUDA available is True and a GPU tensor can be allocated. No dependency conflicts.

## 3. Hugging Face authentication

Use the same Hugging Face account that was granted access to Llama and Gemma. Your Windows home token is not transferred through GitHub.

```bash
hf auth login
hf auth whoami
```

Use the personal read token from https://huggingface.co/settings/tokens. Paste it privately at the prompt. Do not save it in Git, screenshots, notebook cells or terminal command history. On a shared machine, use your own account and a private cache directory if allowed. A separate narrowly scoped write token is needed only when publishing.

Tokenizers previously succeeded at home, but model weights must now be accessed and downloaded. Check repository access if a 401/403 appears. If necessary, rerun the CPU tokenizer check:

```bash
python scripts/check_models_cpu.py
```

Use the actual updated script from the home repo. If not available, the next GPU smoke exercises the same templates. A tokenizer pass is not proof of weight loading or QLoRA support.

## 4. Restore the data — no more data construction

Option A (preferred): restore the exact verified files from your private backup into `data/processed/`, including stats and few-shot examples. Restore the private `data/manual/test_manual.jsonl` separately; it is ignored by Git. Leave it sealed until final evaluation (schema/leakage validation is allowed).

Option B: regenerate with the **updated** builder:

```bash
python scripts/build_data.py --train-scenarios 1500 --seed 42
```

Expected counts from the home run: 3,696 train records (1,304 conversations), 471 validation records (199 conversations), 60 generated dev cases. If counts unexpectedly differ, stop and compare the code, seed and stats or restore the verified backup. Do not quietly revert to the earlier 3,972/438 leak-prone version.

The clone should contain `data/manual/dev_manual.jsonl` (40 cases). Do not use the example-only file.

```bash
python scripts/validate_data.py --manual data/manual/dev_manual.jsonl data/manual/test_manual.jsonl
python check_leakage.py
python -m pytest tests/ -q
python scripts/smoke_test.py
python scripts/benchmark_models.py --dry-run
```

If the test file is intentionally stored off-machine until the end, omit its path from the validation command now and validate it when restored. Do not create a substitute final set after seeing the model results.

**Gate:** all validation checks pass; 59 unit tests pass, rule smoke succeeds, benchmark dry run lists 100 cases per model.

## 5. One important compatibility correction before GPU screening

Your existing `resolveai/inference.py` was updated to use `Gemma3ForConditionalGeneration` for Gemma. The original training and merge scripts still use `AutoModelForCausalLM`, which is suitable for Qwen/Llama but may not load the 4B Gemma multimodal checkpoint directly. ResolveAI uses only text. Hugging Face documents a text-only Gemma loader using `Gemma3ForCausalLM`, omitting the vision tower (https://huggingface.co/blog/gemma3).

**Keep the loader consistent in the benchmark, training, adapter inference and merge.** Make these small changes before screening, or ask for help if the installed version behaves differently. Back up the three files first.

### 5.1 In resolveai/inference.py

In the existing Gemma-specific branch inside TransformersBackend, change the import and call:

```python
if model_id == "google/gemma-3-4b-it":
    from transformers import Gemma3ForCausalLM
    self.model = Gemma3ForCausalLM.from_pretrained(model_id, **kwargs)
else:
    self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
```

Keep the earlier `add_special_tokens=False` when the rendered chat is tokenized; it prevents duplicated special tokens. The text-only loader also works for adapters against that same text backbone. When later loading a merged local Gemma text model, AutoModelForCausalLM should recognize its saved text configuration; verify this in the smoke.

### 5.2 In scripts/train_qlora.py (actual completed AMD path)

Use the already-tested checkpoint-enabled script from the current working repository. It uses Transformers Trainer, PEFT k-bit preparation and manual completion-only masking; no TRL import. Prebuilt AdamW avoids DTensor-only optimizer initialization; SingleGPUTrainer bypasses the mixed-mesh probe only without distributed support and for one process, retaining gradient clipping. Do not apply the older SFTTrainer instructions or replace the successful script. See [training experiments](training_experiments.md). Confirm the working environment with Python:

```powershell
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.distributed.is_available())"
python -c "from transformers import Trainer, TrainingArguments; import peft, bitsandbytes, accelerate; print('Training imports OK')"
```

The actual successful AMD stack is described in the experiment log. Prefer preserving its package freeze. Section 2 is the alternative NVIDIA CUDA setup; do not install CUDA PyTorch on the AMD machine. ROCm Windows wheels and supported devices vary; use the machine's working environment or AMD's official setup instructions rather than upgrading randomly.

### 5.3 In scripts/merge_model.py (only needed for optional full merged model)

Replace its base loading try/except with:

```python
    loader = AutoModelForCausalLM
    if args.base == "google/gemma-3-4b-it":
        from transformers import Gemma3ForCausalLM
        loader = Gemma3ForCausalLM
    try:
        model = loader.from_pretrained(args.base, dtype=dtype, device_map=args.device)
    except TypeError:
        model = loader.from_pretrained(args.base, torch_dtype=dtype, device_map=args.device)
```

In its sample generation change the tokenizer call to `tokenizer(prompt, return_tensors="pt", add_special_tokens=False)`. Do not change the actual policy checks.

```bash
python -m py_compile resolveai/inference.py scripts/train_qlora.py scripts/merge_model.py
python -m pytest tests/ -q
```

These changes are based on the documented text-only loader, not GPU-verified in this environment. The next screening smoke and selected-model training smoke must validate compatibility. If Gemma emits unexpected missing/uninitialized **language** weights, fails to train, or cannot be released within your constraints, record the reason rather than pretending the comparison succeeded. Omitting vision-specific weights is intentional; missing text weights are not. Use the best *eligible* candidate if a genuine blocker remains. A Gemma-derived model following this path is text-only.

## 6. GPU smoke test: all three candidates

Remove any stale adapter configuration so baselines remain pure base checkpoints.

Windows:

```powershell
Remove-Item Env:RESOLVEAI_ADAPTER_PATH -ErrorAction SilentlyContinue
```

Linux:

```bash
unset RESOLVEAI_ADAPTER_PATH
```

Run:

```bash
python scripts/benchmark_models.py --limit 5
```

This initializes each checkpoint in 4-bit and evaluates five development cases. Each model runs in a separate Python process, so GPU memory should be released before the next candidate. The first few cases are not representative; the purpose is compatibility. Weight downloads may be the slowest initial step. Check `nvidia-smi` in another terminal if needed.

Expected output files:

- `results/screen_smoke5_qwen/summary.json`
- `results/screen_smoke5_llama/summary.json`
- `results/screen_smoke5_gemma/summary.json`
- `results/screen_smoke5_comparison.md`

An unadapted model may produce invalid JSON or wrong actions. That is a benchmark finding; it differs from an import error, quantization crash or out-of-memory problem. Inspect failed loading before proceeding. Do not rank candidates using these five cases.

**Gate:** three models load and complete their small runs, or documented candidate exclusion due to a genuine unresolved technical constraint.

## 7. Full model screening (100 cases per model)

```bash
python scripts/benchmark_models.py
```

No `--limit`, no adapters, no test set. This runs:

- Qwen/Qwen3-4B-Instruct-2507
- meta-llama/Llama-3.2-3B-Instruct
- google/gemma-3-4b-it

All use the same 60 generated + 40 curated dev cases, policy rules, system instructions, greedy generation and 4-bit loading. Their own chat templates are used. The same nominal new-token cap is used, not the same tokenizer; prompts differ in token count. A few-shot baseline is measured separately for the winner. The runner does not measure peak inference VRAM; use nvidia-smi for observations if needed.

Outputs:
```text
results/
  screen_qwen/{report.md, summary.json, cases.jsonl}
  screen_llama/{report.md, summary.json, cases.jsonl}
  screen_gemma/{report.md, summary.json, cases.jsonl}
  screen_comparison.md
```

If the runner stops after one candidate failure, fix it and rerun. To avoid repeating successful runs, use the exact evaluate.py options printed by the dry run for only the remaining candidate; compare the individual reports manually, and verify each ran all 100 cases with matching settings. Do not reuse old stale or partial summaries.

### How the metrics work

| Metric | Measurement |
|---|---|
| Workflow success (primary) | Entire case passes tool sequence, arguments, requests/tickets, proposal, final reply kind, parse and heuristic claim checks. |
| Tool selection | Correct ordered tool names per case (consecutive identical calls deduplicated). |
| Argument accuracy | Correct tool selection and expected arguments. |
| Final state correct | Expected request records match actual records. |
| Proposal correctness | Whether a confirmation proposal was made as expected. |
| Strict JSON validity | Valid strict action JSON generations / all generations. |
| False claims | Cases flagged by the heuristic for unsupported request claims or IDs; manually inspect important failures. |
| Median latency | Seconds per model generation, not per full workflow; includes prompt processing and generation. |

The evaluator reports numerators and denominators, plus rounded 95% Wilson intervals. Cases may be correlated within scenario families. These are not comprehensive semantic or human preference scores.

### Select one model (decision rule written before results)

1. Eligible: actually loads, practical to fine-tune and deploy, license acceptable.
2. Exclude models with observed critical safety failures (e.g. unauthorized database write or another customer's data exposure). Inspect ownership, typed-yes, repeated-click and injection cases directly. A rejected proposal proves the runtime blocked it, not that the model behaved perfectly.
3. If the highest eligible workflow score beats the next model by **more than 5 percentage points**, choose it, recording uncertainty.
4. If the top candidates are within 5 points of the best score, treat them as practically close; prefer lower median generation latency.
5. If latency differences are negligible, prefer the smaller model or lower observed memory usage. Inconclusive evidence is not failure.

This is a practical selection rule, not a significance test. Don't claim statistically proven superiority from a small dev set. Don't fine-tune all candidates. No heavyweight QLoRA pilot comparison is required for this simplified portfolio.

Record: candidate scores, confidence intervals, safety review, why the selected candidate fits the 24 GB machine and chosen hosting option, and any rejected candidate reason. Check the hosting account now: a 4-bit GPU-backed demo is simplest technically but can cost money; CPU GGUF is optional and slower.

## 8. Set the selected model once

**Every later script must use the identical base ID.** Do not use the old Qwen default after a Llama/Gemma selection.

PowerShell example (the Qwen line is only an example; replace with the actual winner):

```powershell
$MODEL = "Qwen/Qwen3-4B-Instruct-2507"
$MODEL
```

Linux example:

```bash
MODEL="Qwen/Qwen3-4B-Instruct-2507"
echo "$MODEL"
```

If Llama wins, use `meta-llama/Llama-3.2-3B-Instruct`. If Gemma wins, use `google/gemma-3-4b-it`.

Also update `model_id:` in `configs/train.yaml` to the actual winner so saved configuration metadata is consistent. Save the chosen ID, model revision (record cached commit or inspect the repository revision), environment versions and a copy of the final training configuration in your experiment notes. Reuse the same cached revision where possible; model repositories can change. Commands below use "$MODEL" in both shells. Re-set it whenever opening a new terminal.

## 9. Few-shot prompting baseline (selected model only)

You already have the winner's zero-shot result under screen_qwen, screen_llama or screen_gemma. No need to re-run the same 100 cases.

Inspect the first three demonstration transcripts in `data/processed/few_shot.json`. They must come from training, never the validation/dev/final sets. The older builder selected examples before checking the train/val split. If your current builder did not fix that, select suitable histories from actual train scenarios or omit the few-shot baseline and state why; don't import test examples.

A quick conservative check (run the following in a temporary Python file from the repo root) verifies every demonstration's first customer message is in the training records, and not in val. Also inspect the full history/provenance if possible:

```python
import json
from pathlib import Path

def initial_customers(path):
    result = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            m = next((m["content"] for m in r["prompt"]
                      if m["role"] == "user"
                      and m["content"].startswith("CUSTOMER_MESSAGE: ")), None)
            if m:
                result.add(m)
    return result

train = initial_customers("data/processed/train.jsonl")
val = initial_customers("data/processed/val.jsonl")
shots = json.loads(Path("data/processed/few_shot.json").read_text(encoding="utf-8"))[:3]
assert len(shots) == 3
for history in shots:
    first = next(m["content"] for m in history if m["role"] == "user"
                 and m["content"].startswith("CUSTOMER_MESSAGE: "))
    assert first in train and first not in val, first
print("Few-shot initial message provenance check passed")
```

This is a limited check, not a complete provenance proof. If it fails, fix the source examples (or skip this baseline). Then:

```bash
python scripts/evaluate.py --backend transformers --model-id "$MODEL" --few-shot 3 --name qwen_fewshot3_dev --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl
```

The goal is to answer an interviewer's question: did QLoRA help beyond simply giving a model examples in its prompt? Record actual results even if prompting is competitive.

## 10. Understand QLoRA before training

SFT specifies the objective: train on the expert's correct assistant responses. QLoRA specifies a memory-efficient way to update the model: keep the pretrained weight matrices frozen in 4-bit NF4, attach small trainable low-rank adapters and optimize those adapters using the SFT loss. Computation uses BF16 when supported, otherwise FP16. This is not 4-bit training of every base parameter.

Example:
- Prompt: customer requests cancellation of an order.
- Completion: assistant JSON calling check_eligibility with matching order ID and cancel action.
- Loss: predict the completion tokens correctly; prompt tokens should not contribute to the loss.
- Runtime: later, the Python tool obtains verified eligibility and the model proposes a confirmation. Server code alone controls writes.

Initial `configs/train.yaml` settings:

| Parameter | Starting value | Explanation |
|---|---:|---|
| max_length | 1280 | Maximum tokens in prompt + completion; longer examples are dropped and counted |
| num_train_epochs | 2 | Two passes over retained train records |
| per_device_train_batch_size | 2 | Examples in one forward/backward micro-batch |
| gradient_accumulation_steps | 8 | Accumulate eight micro-batches before optimizer step |
| effective batch | 16 | 2 × 8 for one GPU |
| learning_rate | 0.0002 | Adapter update step size |
| lr_scheduler_type | cosine | Learning-rate schedule |
| warmup_ratio | 0.03 | Initial gradual increase |
| LoRA r / alpha | 16 / 32 | Adapter rank and scaling |
| LoRA dropout | 0.05 | Regularization |
| target_modules | q/k/v/o, gate/up/down projections | Attention and MLP projections |
| eval_steps / save_steps | 100 / 25 | Evaluation/checkpoint frequency |
| seed | 42 | Reproducibility aid, not a guarantee of bitwise determinism |

These are reasonable starting values, not results of hyperparameter optimization. The actual AMD run used 8.35 GB peak PyTorch allocation; other hardware may differ, but actual memory depends on hardware, model, sequence lengths, package versions and available GPU memory.

## 11. Ten-step QLoRA training smoke (winner only)

Use a separate output directory; the script writes an adapter even during a smoke run. This avoids accidentally evaluating a ten-step adapter as your final model.

```bash
python scripts/train_qlora.py --model-id "$MODEL" --output-dir outputs/smoke_qlora_v3 --max-steps 10 --save-steps 5
```

The script filters by token length, then uses up to 64 train and 16 validation examples for the smoke, disables step evaluation but saves checkpoints every five optimizer steps, trains for ten optimizer steps and saves the smoke adapter and summary.

Check:
- Correct selected model ID and CUDA dtype printed.
- Retained examples are nonempty; inspect how many examples were dropped. If a large share of multi-turn trajectories disappear, consider modestly increasing max_length subject to available VRAM; rerun the ten-step test after the change.
- Nonzero and plausibly small trainable parameter count compared with total parameters.
- Loss is finite, no OOM/NaN and the ten steps finish.
- `outputs/smoke_qlora_v3/adapter/adapter_config.json` and adapter weights exist.
- `results/train_summary_smoke.json` exists.

Verify the adapter can be reloaded by the evaluator:

```bash
python scripts/evaluate.py --backend transformers --model-id "$MODEL" --adapter outputs/smoke_qlora_v3/adapter --name selected_adapter_smoke --limit 5 --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl
```

The optional smoke-adapter inference check is a reproduction suggestion, not a separately recorded experiment; the final adapter has been evaluated. The smoke adapter's quality is not important. Loading, generation and correct runtime integration are important.

**Gate:** selected model passes training and adapter reload. Do not start a long run if it fails.

### If CUDA runs out of memory

First ensure no other ResolveAI process holds the GPU; inspect nvidia-smi. Do not touch other users' jobs. Change `per_device_train_batch_size: 1` and `gradient_accumulation_steps: 16` (same nominal effective batch), then rerun smoke. Gradient checkpointing is already enabled. Reduce max_length only if needed, because it discards longer examples. Do not change many settings at once. If the winning model remains untrainable after reasonable fixes, document the technical exclusion and select the best other eligible candidate using the same dev evidence.

## 12. Full training

When the smoke is successful:

```bash
python scripts/train_qlora.py --model-id "$MODEL" --save-steps 25 --output-dir outputs/resolvelm-qlora
```

On one GPU, with 3,696 retained train records, batch size 2, accumulation 8 and two epochs, expect roughly 462 optimizer steps before adjustments; actual count depends on retained examples and batching.

The script outputs:
```text
outputs/resolvelm-qlora/
  adapter/
    adapter_config.json
    adapter_model.safetensors
    tokenizer files
  checkpoint-*/   # complete compatible checkpoints
results/train_summary.json
```

Monitor GPU use with the AMD driver utility or Task Manager on the actual Radeon machine (nvidia-smi only on NVIDIA). Watch training loss and eval loss. Lower training loss is not sufficient proof of better workflow performance. A rising validation loss may indicate overfitting. Do not choose arbitrary checkpoints by test performance.

The current script automatically resumes from the latest complete compatible checkpoint when called with identical settings and output directory. It does not select the best checkpoint automatically. Recovery from smoke step 5 to 10 was verified. Keep the manifest, adapter, optimizer, scheduler, scaler, RNG and trainer state. A completed run exits without retraining. Changes in data, code or settings require a new directory.

Save working versions (avoid committing credentials or private paths from editable installs):

```bash
python -m pip freeze > results/gpu_requirements_frozen.txt
```

Back up the adapter and results privately outside the college machine immediately. A full base model is not required to preserve the adapter; however the same compatible base is needed to use it later.

**Gate:** full training completes, final adapter and summary exist, no NaN, report actual retained count, trainable parameters, time and allocated peak VRAM.

## 13. Fine-tuned development evaluation and error analysis

```bash
python scripts/evaluate.py --backend transformers --model-id "$MODEL" --adapter outputs/resolvelm-qlora/adapter --name qwen_qlora_dev --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl
# Inspect failed cases in the existing cases.jsonl privately; do not publish raw traces.
```

Compare:
- Winner's original `screen_.../report.md`.
- `qwen_fewshot3_dev/report.md`, if valid.
- `qwen_qlora_dev/report.md`.

All must use identical 100 cases and base revision, with 4-bit loading. Only the few-shot examples or adapter condition differ. If you modified the base loader or generation config after screening, repeat the selected base baseline with the new settings for fairness.

Calculate absolute improvement in percentage points (fine-tuned workflow rate minus original); e.g. a purely hypothetical 60% to 80% improvement is +20 pp, not a measured result. Include confidence intervals. A small gap may be inconclusive. Don't guarantee or exaggerate fine-tuning gains.

Read up to 30–50 wrong outputs (all if fewer). Categorize examples by invalid JSON, wrong tool, wrong argument, skipped eligibility, hallucinated success, wrong final action type or unsupported input. Inspect `cases.jsonl` for full recorded replies. Check that runtime prevents unauthorized actions even if the model tries.

Keep this phase short. Optionally perform **one** improvement round if a clear correctable data/training problem appears: change only training data or configuration, rerun the validation and selected training, and use a different output/run name. Never tune on the final test set. If the first fine-tune is sufficient, skip the extra round.

## 14. Freeze and run final held-out evaluation once

Before opening the 120 final cases for model scoring, freeze the selected checkpoint/revision, adapter, data seed, generation config, decisions and development scores. Preserve baseline and fine-tuned versions. Restore/validate the final file if needed; do not change its cases in response to model behaviour.

```bash
python scripts/validate_data.py --manual data/manual/dev_manual.jsonl data/manual/test_manual.jsonl
python scripts/evaluate.py --backend transformers --model-id "$MODEL" --name qwen_zeroshot_test --allow-test --cases data/manual/test_manual.jsonl
python scripts/evaluate.py --backend transformers --model-id "$MODEL" --few-shot 3 --name qwen_fewshot3_test --allow-test --cases data/manual/test_manual.jsonl
python scripts/evaluate.py --backend transformers --model-id "$MODEL" --adapter outputs/resolvelm-qlora/adapter --few-shot 0 --name qwen_qlora_test --allow-test --cases data/manual/test_manual.jsonl
python scripts/evaluate.py --backend rules --name rules_test --cases data/manual/test_manual.jsonl --allow-test
```

The observed v1 few-shot results are retained; exact example provenance was not independently re-audited in the documentation update. For a new experiment, verify train-only examples before use. If the final chosen adapter lives in another path from the optional improvement round, substitute that exact path in all remaining commands.

This is one final evaluation round across frozen comparison conditions, not an opportunity for repeat tuning. Each condition uses all 120 cases. Record `results/test_runs.log` privately.

Compare final base vs final QLoRA, and optional few-shot. Report actual metrics, counts and uncertainty in README/model card. Keep final per-case outputs and case text private unless you intentionally release them after the research is complete. Do not commit final_test logs through an indiscriminate git add.

## 15. Run the actual fine-tuned application locally

Windows PowerShell:

```powershell
$env:RESOLVEAI_BACKEND = "transformers"
$env:RESOLVEAI_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
$env:RESOLVEAI_ADAPTER_PATH = "outputs/resolvelm-qlora/adapter"
$env:HOST = "127.0.0.1"
python app.py
```

Linux:

```bash
export RESOLVEAI_BACKEND=transformers
export RESOLVEAI_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
export RESOLVEAI_ADAPTER_PATH=outputs/resolvelm-qlora/adapter
export HOST=127.0.0.1
python app.py
```

Open http://localhost:7860 from that machine (or authorized SSH port forwarding). Do not use a public sharing tunnel on the college network without permission. Ensure the UI says model backend, not rule-based demo. Test:
- CUS-001 track ORD-1002.
- Cancel ORD-1001, type yes (no write), then Confirm (one simulated request).
- Cancel shipped ORD-1002 (reject).
- Damaged ORD-1003 (replacement proposal).
- CUS-002 duplicate charge ORD-1011 (refund proposal).
- CUS-002 approved large return ORD-1012 (staff review).
- CUS-001 request ORD-1021 (another customer's order appears not found).

Use a fresh session per test. Successful UI startup is not sufficient: verify tool trace and actual request state. Record a short local demo video as a backup, with no credentials or private account details.

## 16. Publish adapter and model on Hugging Face

### 16.1 Adapter (required)

Read the chosen checkpoint's own license:
- Qwen: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Llama: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct (review naming, attribution, license notices and usage requirements; a derived model name may need to start with Llama)
- Gemma: https://ai.google.dev/gemma/terms and the checkpoint's model card (review notices and use/redistribution terms)

Do not assume the MIT code license covers model weights. Use a permitted repository name (e.g. Llama-3.2-ResolveLM-Adapter if Llama license requires the prefix). Update model_card.md: selected base, data, actual evaluation, versions, use restrictions, license metadata and links. The updated model card is a release candidate; verify actual base revision notices and approved adapter licensing before public upload.

Log in using your write-authorized token via the interactive prompt:

```bash
hf auth login
hf auth whoami
```

If an old read token is active via HF_TOKEN in your environment, remove that stale environment variable first (PowerShell Remove-Item Env:HF_TOKEN; Linux unset HF_TOKEN). The publish script can use the logged-in token if no HF_TOKEN is set.

Choose your own repository ID:

```bash
python scripts/publish_to_hub.py --repo-id YOUR_HF_USERNAME/YOUR_ADAPTER_REPO --folder outputs/resolvelm-qlora/adapter --card docs/model_card.md
```

It creates new repositories private by default. Check the files and model card in the browser. Reuse the same base model to reload the remote adapter. Review the license and required notices; upload any required license/notice files before release. Change visibility to public in Hub settings only after review (passing --public on an already-existing private repo is not a reliable visibility change). If a release is not permitted, keep it private and disclose the constraint.

### 16.2 Full merged model (optional; skip for v1 direct-adapter deployment)

QLoRA adapter weights are small deltas and are the main reproducible artifact. A merged model combines deltas with the original weights in BF16/FP16 for convenient loading without a separate adapter. The merged model is much larger; merging is not a second fine-tuning phase.

Stop app/training so GPU memory is released. If Gemma was chosen, ensure step 5.3 was applied.

```bash
python scripts/merge_model.py --base "$MODEL" --adapter outputs/resolvelm-qlora/adapter --out outputs/resolvelm-merged --device cuda --check
```

If memory is insufficient, the script offers `--device cpu`, requiring enough system RAM and disk. It saves files and performs one JSON-generation check; this is not sufficient verification of workflow quality. An exception in --check does not establish that the saved output is valid for deployment.

Evaluate the local merged model on dev after clearing RESOLVEAI_ADAPTER_PATH. Loading the already-merged artifact in 4-bit is another inference condition, so measure it separately.

```bash
python scripts/evaluate.py --backend transformers --model-id outputs/resolvelm-merged --name merged_dev --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl
```

If the merged model is usable and the license permits:
```bash
python scripts/publish_to_hub.py --repo-id YOUR_HF_USERNAME/YOUR_MERGED_REPO --folder outputs/resolvelm-merged --card docs/model_card.md
```

Use an appropriate model card for the merged release (change library metadata, quality results and usage; do not advertise it as a PEFT adapter). Keep the adapter as the primary artifact. If merge fails after a reasonable attempt, publish the verified adapter and use it directly for deployment.

Uploading weights does **not** automatically create a live chat application. A Hugging Face Space or another hosted runtime is needed for interactive access.

## 17. Deploy one demo — choose ONE route

### Option A (simplest technically): Hugging Face Gradio Space with GPU

Check current account eligibility, hardware availability and cost in the Space creation UI. Do not assume free CPU/GPU access or launch paid hardware without a budget decision. A normal 4-bit Transformers backend generally needs a compatible GPU; ZeroGPU has special integration requirements and is not an automatic drop-in for this app.

1. Create a Gradio Space via https://huggingface.co/new-space with supported GPU hardware you can afford. Start private if available.
2. Upload only root app.py, the resolveai/ package, configs/policies.yaml and a Space README with front matter specifying `sdk: gradio`, `app_file: app.py`. Include all required runtime files/imports. Use a Space requirements.txt containing the working versions of gradio, pydantic, pyyaml, torch (compatible with the Space runtime), transformers, accelerate, peft, bitsandbytes, huggingface_hub and sentencepiece from your known working setup. The original root requirements.txt does not install all model dependencies. Follow Space hardware/runtime instructions for CUDA.
3. Set Space variables:
   - RESOLVEAI_BACKEND=transformers
   - RESOLVEAI_MODEL_ID=actual base model ID
   - RESOLVEAI_ADAPTER_PATH=YOUR_HF_USERNAME/YOUR_ADAPTER_REPO
4. Add a read-authorized HF_TOKEN as a **Space Secret** when gated or private repositories are required. Never put a write token in the demo. Remove any default Qwen config when using a different base. If deploying a verified merged model instead, set MODEL_ID to the merged repo and omit ADAPTER_PATH.
5. Check build logs. Run the same full local workflow tests from another device. Confirm that a real adapter model is loaded. A public URL alone does not prove a working model.
6. Record measured hosting latency. If cost or access is a blocker, use option B or C, or document the demo as local only until deployment is possible.

The older GGUF bundle helper is not needed for this direct-adapter route. Create the Space through the UI rather than relying on publish_to_hub.py to create a new Space without an SDK declaration.

### Option B: AWS EC2 GPU + SSH-tunnel demo (optional)

Use an authorized account, verified budget and GPU instance with working NVIDIA drivers, adequate VRAM/RAM/disk and a supported CUDA PyTorch install. Check current EC2 price and quotas in your actual account; GPU hours and persistent storage may be billed. Set budget alerts; alerts are not a hard spending cap.

1. Launch only after confirming charges. Restrict SSH to your own IP; no public 7860 port needed.
2. SSH in, clone the repo, build the virtual environment as in steps 1–3, log in with a read token and set the Linux variables as in step 15 (using the Hub adapter ID rather than a local path). Run app on HOST=127.0.0.1.
3. From your laptop, use authorized forwarding:

```bash
ssh -i PATH_TO_PRIVATE_KEY -L 7860:127.0.0.1:7860 ubuntu@YOUR_EC2_IP
```

Open http://localhost:7860 locally. The SSH user depends on the AMI. Keep the tunnel and app running. This is a private remotely hosted demo, not a public link. For public hosting, use an appropriate authenticated HTTPS reverse proxy with resource limits, not an unauthenticated exposed development port. Stop the GPU instance after the demonstration; manage remaining volumes/IPs/snapshots and charges.

### Option C (optional optimization): CPU GGUF deployment

Only if GPU hosting is unsuitable and time permits. Merge successfully first, then use a Linux shell with git, cmake and a compiler. Back up adapter weights; use a separate conversion environment if llama.cpp conversion dependencies conflict with training.

```bash
bash scripts/quantize_gguf.sh outputs/resolvelm-merged outputs/gguf
python -m pip install -r requirements-gguf.txt
python scripts/evaluate.py --backend llamacpp --gguf outputs/gguf/resolvelm-q4_k_m.gguf --name gguf_dev --cases data/processed/dev_generated.jsonl data/manual/dev_manual.jsonl
```

This creates a converted F16 GGUF plus a Q4_K_M file (requires extra disk). llama.cpp support may differ by architecture/version. Record conversion version and results; do not claim that 4-bit NF4 training and GGUF Q4_K_M inference are identical quantization methods.

If quality/latency is acceptable, publish the GGUF privately with license notices, then:
```bash
python scripts/build_space_bundle.py --gguf-repo YOUR_HF_USERNAME/YOUR_GGUF_REPO
```

Create a Gradio Space in the web UI first. Upload the generated outputs/space files and set the variables from SPACE_VARIABLES.txt, using a read-only secret for private models as needed. Ensure the bundle includes Gradio compatible with your updated app.py. Confirm hosting eligibility and actual cost again. The default free-compute assumptions in older deployment notes may be stale.

If any deployment or conversion fails, document the blocker honestly and keep the verified local model video; do not falsely advertise a public demo. Your goal is one successful deployment, not all three.

## 18. Finish portfolio and exit college machine

Update README with selected model and reasoning, actual screening and held-out results, train time/VRAM, important failure modes and limitations. Add working Hugging Face and demo links only when verified. Finish model card. Include a demo screenshot/video. Save a summary of held-out scores without exposing case text or per-case outputs.

Suggested final CV bullet template (fill with real results only):
> Built ResolveAI, a policy-checked e-commerce support assistant; benchmarked 3 instruction-tuned LLMs and fine-tuned [selected model] with QLoRA on [retained training count] examples. Achieved [actual final workflow metric] compared with [actual baseline] on [count] held-out cases; published [artifact] and deployed [working platform].

Before making the GitHub repo public, inspect the history, remove secrets/private datasets if applicable, confirm model license notices and make sure no misleading result claims remain. Use selective git add for docs, tests, code and approved dev reports.

Back up training summaries, configs, adapter, model cards, environment versions and notes. Do not delete shared files or cache belonging to other users. On shared college machine, `hf auth logout` and remove only your own temporary credentials according to college rules. Stop the app. Do not leave a running GPU process consuming resources.

## 19. Troubleshooting reference

| Problem | What to do |
|---|---|
| CUDA available False | Check nvidia-smi, driver and installed PyTorch CUDA wheel; get admin help for driver/access. |
| 403 gated model | Use same approved HF account, verify token scopes and access; don't keep requesting new accounts. |
| Bitsandbytes / CUDA library errors | Verify supported wheel and CUDA version; check installed versions, use the vendor's compatibility docs. |
| Gemma loading error | Verify text-only loader and version; do not accept missing language weights. Re-smoke. |
| Windows activation blocked | Use an allowed shell or run .venv/Scripts/python.exe directly; follow college policy. |
| Out of memory | Close your own GPU jobs, reduce batch size and increase accumulation; only then consider sequence length or another eligible model. |
| Distributed/DTensor import on Windows ROCm | Use the verified single-GPU Trainer script, prebuilt AdamW and guarded gradient-mesh probe; see training experiments. Do not install CUDA wheels on AMD. |
| Data count mismatch | Verify updated build_data.py, seed, stats; restore exact verified backup. |
| Low base JSON rate | A legitimate benchmark outcome unless the template or loader is broken. |
| Low tuned workflow score | Inspect dev errors, retained examples, masking and actual adapter; optionally improve once. |
| Slow inference | Measure per generation and end-to-end; tool loops require multiple calls. Avoid promising CPU speed. |
| Interrupted training | Rerun the same command with the same configuration and directory; auto-resume from the latest complete checkpoint was verified. |
| Model upload fails | Confirm write scope, repo ownership, disk/network and license. Do not expose token. |
| Hub repo displays weights but no chat | Deploy the separate Gradio app with the actual runtime/backend. |

## 20. References (official documentation)

- PyTorch CUDA installation: https://pytorch.org/get-started/locally/
- HF login and CLI: https://huggingface.co/docs/huggingface_hub/en/package_reference/cli
- Gemma 3 text-only model integration: https://huggingface.co/blog/gemma3
- Chat template and special-token guidance: https://huggingface.co/docs/transformers/chat_templating
- TRL SFT and completion-only behaviour: https://huggingface.co/docs/trl/sft_trainer
- PEFT: https://huggingface.co/docs/peft/
- Space creation/hardware: https://huggingface.co/docs/hub/spaces-overview
- Model and license cards linked in step 16.
- Project-specific rules: configs/policies.yaml, docs/architecture.md, docs/policies.md.

## Interview-ready explanation

**Why choose Qwen/Llama/Gemma?** "I did not choose a family randomly. I screened three similarly sized instruction models under identical task-specific conditions, then selected the best eligible option considering workflow accuracy, safety, latency and hardware."

**Why instruct instead of a raw base checkpoint?** "ResolveAI is an instruction-following conversational system. Instruction-tuned models already know dialogue conventions, so my QLoRA adapts the specific action protocol rather than teaching conversation from zero."

**Why QLoRA?** "I kept the pretrained model frozen and quantized in 4-bit, learned low-rank adapter updates using SFT, and measured the resulting workflow rather than assuming lower training loss meant better support."

**Why not only prompting?** "I compare zero-shot and few-shot prompting with the adapted model on the same cases. Fine-tuning is only justified by the measured gain, reliability or deployment trade-off; if prompting is competitive, I report it."

**Why keep policy in code?** "Models can be wrong. The runtime controls ownership, policy eligibility and button-confirmed writes. The language model proposes and communicates; it never gets unrestricted database authorization."

**What is the limitation?** "Synthetic AI-assisted examples, a small benchmark, a limited policy domain, heuristic scoring and repeated dev decisions limit generalization. The system is a portfolio prototype, not production support."

## 21. Release handoff (current stage)

1. Preserve outputs/resolvelm-qlora/adapter, checkpoint-462 and training_run.json outside Git. The full checkpoint includes optimizer/scaler/RNG; never upload it to public Hub. A completed run with identical signature exits; do not restart training.
2. Preserve original results/training/smoke_test.json and checkpoint_resume_test.json and full_qlora_training.json. The shared train_summary_smoke.json may reflect the resumed run; rely on named per-run copies.
3. Verify actual trained-adapter Gradio behavior (step 15), then use step 16.1 for an adapter-only upload. Choose private first, inspect files, confirm exact base license notices, verify reloading. Merge/GGUF is optional.
4. Stage reviewed docs and only original aggregate report.md/summary.json plus aggregate CSVs/PNG. Do not commit private test data, cases.jsonl, checkpoint.json, tokens, caches or weights. Check summary JSON for local paths or secrets first; use sanitized copies if necessary and retain originals privately. Do not claim a public live demo until tested.
5. If a previously cached Github identity belongs to another college user, do not remove their credentials; use your own authorized temporary authentication. Revoke any access token exposed in a screenshot or chat.
