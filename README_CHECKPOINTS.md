# ResolveAI — resume and checkpoint update

## Install (Windows, from the project root)

1. Stop currently running benchmark/training with Ctrl+C. Let any active checkpoint save finish first.
2. Back up these existing files: `scripts/evaluate.py`, `scripts/benchmark_models.py`, `scripts/train_qlora.py`.
3. Extract this ZIP. Copy its four `scripts/*.py` files into the project's existing scripts folder, replacing the three existing scripts. Do not replace `resolveai/inference.py`, the datasets, configs, or results.
4. Activate the working ROCm environment:
   ```powershell
   .\.venv-amd\Scripts\Activate.ps1
   python -m py_compile scripts/resume_utils.py scripts/evaluate.py scripts/benchmark_models.py scripts/train_qlora.py
   python scripts/benchmark_models.py --dry-run
   ```

## Model cache

Keep the cache that contains the already downloaded weights. For the recorded college machine, the log showed:
```powershell
$env:HF_HOME = "$env:USERPROFILE\.cache\huggingface"
$env:HF_HUB_CACHE = "$env:HF_HOME\hub"
Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
```
Use the actual cache location if different. Hugging Face can reuse complete files and may resume/reuse partial downloads, depending on backend and cache state. Leave network access enabled until Gemma finishes. Once ALL weights and config/tokenizer files are cached, set `$env:HF_HUB_OFFLINE = "1"` for offline runs. Do not delete cached blobs/snapshots or incomplete files.

## Evaluation

Your existing Qwen and Llama reports contain all five smoke cases; Gemma was interrupted during download. If the previous smoke reports exist, and the data/runtime settings are unchanged, use:
```powershell
python scripts/benchmark_models.py --limit 5 --reuse-legacy
```
The script checks old model ID, adapter, case count, case paths and ordered case IDs. Old reports lack a full fingerprint, so importing them is explicit and only for smoke results. Alternatively, run Gemma alone without importing any legacy report:
```powershell
python scripts/benchmark_models.py --model gemma --limit 5
```

For the real 100-case comparison:
```powershell
python scripts/benchmark_models.py
```
Re-run the SAME command when returning. Each model has its own checkpoint.json containing completed cases, and cases.jsonl is updated each time. Already completed models do not load their weights again. Partial cases restart at their beginning. Smoke and full evaluations are separate experiments; the five smoke cases are evaluated again in the full run. The test set stays sealed during model selection.

You can run only one model, e.g. `python scripts/benchmark_models.py --model qwen`. Run the all-model command to assemble the comparison. If code/data/settings change, use a new `--tag` (e.g. `--tag v2`) or a new `--name` for direct evaluation.

The same resume behavior applies to any `scripts/evaluate.py` invocation (few-shot, fine-tuned, GGUF, final test). Repeat identical arguments and preserve the named directory. For final evaluation include the original `--allow-test` option. Do not run two processes writing to the same result directory.

## QLoRA training (after selecting the model)

Replace the example model ID with the actual winner. Smoke run:
```powershell
python scripts/train_qlora.py --model-id Qwen/Qwen3-4B-Instruct-2507 --max-steps 10 --save-steps 5 --output-dir outputs/smoke_qlora
```
Full training (example):
```powershell
python scripts/train_qlora.py --model-id Qwen/Qwen3-4B-Instruct-2507 --save-steps 25 --output-dir outputs/resolvelm-qlora
```
Repeat the corresponding command verbatim on restart, including max-steps, model and output dir. Do not change max-steps to the number of remaining steps. Checkpoints contain model adapter, optimizer, scheduler, RNG and Trainer progress. The standard Trainer resume mechanism restores applicable additional state, such as the AMP scaler, as saved by the installed library. The three most recent checkpoints are retained (or more if configured). Interrupted incomplete checkpoint directories are preserved under incomplete-checkpoint-* and not restored. Last completed checkpoint is automatically selected. An output directory with old untracked files is refused; use a new output dir for a new experiment.

Smoke and full training use different directories. The small smoke subset is NOT used to initialize full training. If you want to confirm resuming on your GPU, use a fresh smoke directory, wait for the checkpoint-5 confirmation message, press Ctrl+C before step 10 completes, then run the same command. Verify the resume message says checkpoint-5 and training finishes. A completed run writes adapter/ plus training_summary.json and training_complete.json.

The new training script uses FP16 on AMD ROCm and BF16 on NVIDIA if supported. A Gemma training run needs its own smoke verification (different architecture). Its training loader uses the full pretrained conditional-generation architecture with language-only LoRA target modules; this is not a verification of your existing inference loader.

## What to keep

- `results/`: evaluation reports and checkpoint.json files.
- `outputs/`: training run manifest, checkpoint-* folders, final adapter, training summary.
- The validated data and policy files, source code, training config, and virtual environment dependency versions.
- Model cache (especially on the college/shared machine).

Back up private checkpoints to another permitted disk before leaving college if the PC may reset. Do not commit model weights, optimizer state, HF tokens, virtual environments, or sealed test cases to GitHub. Use a private backup for checkpoints. Source files and documentation can be committed.

## Limitations and verification

- Every finished evaluation case is saved; the in-flight case may need to run again. Training resumes only at the last successfully saved optimizer step. Up to roughly one checkpoint interval of work can be lost. Checkpoint files are screened for required files and completion markers, not fully cryptographically validated.
- Evaluation/training reject changed settings, datasets and package versions, and hash local model artifacts. Remote repository IDs are not immutable weight revisions; keep the same cached snapshot for reproducibility. Do not change runtime code during a resumed run.
- Training and inference GPU execution has not been tested in this packaging environment. Follow the above smoke procedure before full QLoRA. Merge/quantization/export are not made step-resumable by this patch; rerun an incomplete export. Model uploads/downloads have their own service-side caching behavior.
- CPU-tested using the project's rule backend: interruption after 2/5 cases, resume remaining 3, skip completed evaluation, reject changed limit, and model benchmark dry-run. Mock checkpoint test confirms a marked checkpoint is selected over a newer incomplete one.
