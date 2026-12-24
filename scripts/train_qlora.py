"""QLoRA supervised fine-tuning.

    python scripts/train_qlora.py                      # full run using configs/train.yaml
    python scripts/train_qlora.py --max-steps 10       # quick smoke test with checkpoints
    python scripts/train_qlora.py --model-id Qwen/Qwen2.5-1.5B-Instruct --output-dir outputs/small

Uses the single-GPU Transformers Trainer (no TRL or distributed backend).
Loss is computed on the target assistant completion and its end-of-turn tokens.
Prompt tokens, earlier assistant turns and padding are masked with -100.
"""
import argparse
import inspect
import json
from datetime import datetime
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resolveai.config import ROOT, load_yaml
from resume_utils import (artifact_identity, atomic_json, digest, file_digest,
                          latest_trainer_checkpoint, read_json, valid_trainer_checkpoint, versions)


def accepted(cls, **kwargs):
    """Keep only the keyword arguments this version of the library understands.

    Transformers has renamed some arguments; map known aliases before filtering.
    """
    aliases = {"max_length": "max_seq_length", "eval_strategy": "evaluation_strategy",
               "processing_class": "tokenizer"}
    params = set(inspect.signature(cls).parameters)
    out = {}
    for key, value in kwargs.items():
        if key in params:
            out[key] = value
        elif aliases.get(key) in params:
            out[aliases[key]] = value
    return out


def encode_completion(example, tokenizer, max_length):
    """Encode one prompt/completion pair without supervising the prompt."""
    prompt = example["prompt"]
    completion = example["completion"]
    if len(completion) != 1 or completion[0]["role"] != "assistant":
        raise ValueError("Expected exactly one assistant completion")
    prefix = tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        prompt + completion, tokenize=False, add_generation_prompt=False)
    if not full.startswith(prefix):
        raise ValueError("Chat template does not preserve the generation prefix")
    prompt_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    n = len(prompt_ids)
    if n == 0 or len(ids) <= n or ids[:n] != prompt_ids:
        raise ValueError("Prompt token boundary mismatch; refusing incorrect loss masking")
    if len(ids) > max_length:
        return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * n + ids[n:]}


def padded_batch(features, pad_id):
    """Right-pad a batch, masking every padding position from loss."""
    width = max(len(f["input_ids"]) for f in features)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for f in features:
        n = width - len(f["input_ids"])
        batch["input_ids"].append(f["input_ids"] + [pad_id] * n)
        batch["attention_mask"].append(f["attention_mask"] + [0] * n)
        batch["labels"].append(f["labels"] + [-100] * n)
    return batch


def checkpoint_ready(path):
    if not valid_trainer_checkpoint(path):
        return False
    marker = read_json(path / "checkpoint_complete.json")
    return (not marker.get("requires_scaler", False)
            or ((path / "scaler.pt").is_file()
                and (path / "scaler.pt").stat().st_size > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train.yaml")
    ap.add_argument("--model-id")
    ap.add_argument("--output-dir")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N steps (smoke test)")
    ap.add_argument("--report-to", default="none", help="e.g. wandb, tensorboard")
    ap.add_argument("--save-steps", type=int, help="checkpoint interval in optimizer steps (default: 25 full, 5 smoke)")
    args = ap.parse_args()
    if args.max_steps == 0 or args.max_steps < -1:
        ap.error("--max-steps must be -1 or positive")
    if args.save_steps is not None and args.save_steps < 1:
        ap.error("--save-steps must be positive")

    cfg = load_yaml(args.config)
    model_id = args.model_id or cfg["model_id"]
    smoke = args.max_steps > 0
    output_dir = Path(args.output_dir or ("outputs/smoke_qlora" if smoke else cfg["output_dir"]))
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    save_every = args.save_steps or (min(5, args.max_steps) if smoke else 25)

    import torch
    import transformers
    from datasets import load_dataset, Dataset, DatasetDict
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback, set_seed
    from transformers import Trainer, TrainingArguments
    import peft

    if not torch.cuda.is_available():
        raise SystemExit("No GPU available through PyTorch CUDA/HIP. Activate the correct environment and check the GPU.")

    set_seed(cfg["seed"])
    use_bf16 = torch.version.hip is None and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"model: {model_id} | dtype: {dtype} | smoke test: {smoke}")

    # A run is identified by its data, model and training settings.
    settings = {
        "schema": 2, "training_backend": "transformers.Trainer (single-GPU compatibility)",
        "completion_only_loss": True, "optimizer": "prebuilt_adamw_torch", "model_id": model_id, "model_artifact": artifact_identity(model_id),
        "config": cfg, "max_steps": args.max_steps, "save_steps": save_every,
        "report_to": args.report_to, "dtype": str(dtype), "hip": torch.version.hip,
        "data": {k: file_digest(ROOT / cfg[k]) for k in ("train_file", "val_file")},
        "script_sha256": file_digest(__file__),
        "versions": versions("torch", "transformers", "peft", "bitsandbytes",
                             "datasets", "accelerate"),
    }
    signature = digest(settings)
    manifest = output_dir / "training_run.json"
    complete = output_dir / "training_complete.json"
    if manifest.exists():
        if read_json(manifest).get("signature") != signature:
            raise SystemExit("Training settings/data/code differ. Use a NEW --output-dir; existing run preserved.")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise SystemExit("Output directory contains an older untracked run. Choose a NEW --output-dir.")
        atomic_json(manifest, {"signature": signature, "settings": settings})
    if complete.exists():
        adapter = output_dir / "adapter"
        if (read_json(complete).get("signature") == signature
                and (adapter / "adapter_config.json").is_file()
                and any((adapter / x).is_file() for x in ("adapter_model.safetensors", "adapter_model.bin"))
                and (output_dir / "training_summary.json").is_file()):
            print(f"Training already complete: {adapter}. Nothing to resume.")
            return
        raise SystemExit("Completion marker exists but final artifacts are missing. Preserve this run and investigate.")

    # A power loss during save can leave an incomplete checkpoint. Preserve it,
    # but never ask Trainer to restore from it.
    for path in output_dir.glob("checkpoint-*"):
        if path.is_dir() and not checkpoint_ready(path):
            archive = output_dir / ("incomplete-" + path.name + "-" + datetime.now().strftime("%Y%m%d%H%M%S%f"))
            path.rename(archive)
            print(f"Preserved incomplete checkpoint: {archive.name}")
    latest = latest_trainer_checkpoint(output_dir)
    if latest:
        print(f"Resuming full training state from {latest}", flush=True)
    else:
        print("No complete checkpoint found. Starting training at step 0.", flush=True)

    class DurableCheckpointCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if not valid_trainer_checkpoint(path, require_marker=False):
                raise RuntimeError(f"Checkpoint is missing full Trainer state: {path}")
            requires_scaler = getattr(trainer.accelerator, "scaler", None) is not None
            scaler_path = path / "scaler.pt"
            if requires_scaler and (not scaler_path.is_file() or scaler_path.stat().st_size == 0):
                raise RuntimeError(f"FP16 scaler state missing: {scaler_path}")
            atomic_json(path / "checkpoint_complete.json",
                        {"step": state.global_step, "requires_scaler": requires_scaler})
            print(f"Full training checkpoint saved: {path}", flush=True)
            return control

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    data = load_dataset("json", data_files={
        "train": str(ROOT / cfg["train_file"]), "validation": str(ROOT / cfg["val_file"])})
    max_length = cfg["max_length"]
    encoded = {}
    for split, rows in data.items():
        kept = []
        for index, example in enumerate(rows):
            try:
                record = encode_completion(example, tokenizer, max_length)
            except ValueError as exc:
                raise ValueError(f"{split} record {index}: {exc}") from exc
            if record is not None:
                kept.append(record)
        if not kept:
            raise SystemExit(f"No usable examples in {split}")
        encoded[split] = Dataset.from_list(kept)
        print(f"{split}: kept {len(kept)} of {len(rows)} examples (max_length={max_length})")
    data = DatasetDict(encoded)
    print("Completion-only masking: PASSED (all retained records have target tokens).")

    def collator(features):
        return {k: torch.tensor(v, dtype=torch.long)
                for k, v in padded_batch(features, tokenizer.pad_token_id).items()}

    if smoke:
        data["train"] = data["train"].select(range(min(64, len(data["train"]))))
        data["validation"] = data["validation"].select(range(min(16, len(data["validation"]))))

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    load_kwargs = dict(quantization_config=quant, device_map={"": 0})
    # Recent Transformers supports disabling optional kernels on Windows.
    if int(transformers.__version__.split(".")[0]) >= 5:
        load_kwargs["use_kernels"] = False
    loader = AutoModelForCausalLM
    targets = cfg["lora"]["target_modules"]
    if model_id == "google/gemma-3-4b-it":
        from transformers import Gemma3ForConditionalGeneration
        loader = Gemma3ForConditionalGeneration
        # Only adapt the language-model projections, not the vision encoder.
        import re
        targets = r".*language_model.*\.(" + "|".join(map(re.escape, targets)) + r")"
    try:
        model = loader.from_pretrained(model_id, dtype=dtype, **load_kwargs)
    except TypeError:  # older transformers
        model = loader.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs)
    model.config.use_cache = False

    lora = LoraConfig(
        r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
        target_modules=targets, bias="none", task_type="CAUSAL_LM")

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, lora)

    train_args = TrainingArguments(**accepted(
        TrainingArguments,
        output_dir=str(output_dir),
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_ratio=cfg["warmup_ratio"],
        weight_decay=cfg["weight_decay"],
        logging_steps=2 if smoke else cfg["logging_steps"],
        eval_strategy="no" if smoke else "steps",
        eval_steps=cfg["eval_steps"],
        save_strategy="steps",
        save_steps=save_every,
        save_total_limit=max(3, cfg["save_total_limit"]),
        save_only_model=False,
        ignore_data_skip=False,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        dataloader_pin_memory=False,
        label_names=["labels"],
        prediction_loss_only=True,
        seed=cfg["seed"],
        report_to=args.report_to,
    ))

    # Prebuild AdamW on the already-loaded single GPU. This bypasses the
    # Trainer's automatic optimizer creation, which imports DTensor on
    # Windows ROCm builds without torch.distributed support.
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_args.learning_rate,
        weight_decay=train_args.weight_decay,
        betas=(train_args.adam_beta1, train_args.adam_beta2),
        eps=train_args.adam_epsilon,
        foreach=False,
        fused=False,
    )
    print("Single-GPU AdamW optimizer initialized.", flush=True)

    class SingleGPUTrainer(Trainer):
        """Skip the DTensor-only check on runtimes built without distributed support."""

        def _has_mixed_mesh_grads(self, model):
            if not torch.distributed.is_available():
                if self.accelerator.num_processes != 1:
                    raise RuntimeError("This compatibility path requires one process.")
                return False
            return super()._has_mixed_mesh_grads(model)

    trainer = SingleGPUTrainer(**accepted(
        Trainer,
        model=model,
        args=train_args,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        processing_class=tokenizer,
        data_collator=collator,
        optimizers=(optimizer, None),
    ))
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    trainer.add_callback(DurableCheckpointCallback())
    started = time.time()
    train_result = trainer.train(resume_from_checkpoint=str(latest) if latest else None)
    minutes = (time.time() - started) / 60

    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "model_id": model_id, "smoke_test": smoke, "seed": cfg["seed"],
        "training_backend": "transformers.Trainer (single-GPU compatibility)", "completion_only_loss": True,
        "optimizer": "prebuilt_adamw_torch",
        "train_metrics": train_result.metrics,
        "train_examples": len(data["train"]), "val_examples": len(data["validation"]),
        "trainable_parameters": trainable, "total_parameters": total,
        "train_minutes_this_invocation": round(minutes, 1),
        "resumed_from": str(latest) if latest else None,
        "save_steps": save_every, "global_step": trainer.state.global_step,
        "run_signature": signature,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "final_eval": None if smoke else trainer.evaluate(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__},
        "config": cfg,
    }
    out = ROOT / "results" / ("train_summary_smoke.json" if smoke else "train_summary.json")
    out.parent.mkdir(exist_ok=True)
    atomic_json(output_dir / "training_summary.json", summary)
    atomic_json(out, summary)
    atomic_json(complete, {"signature": signature, "global_step": trainer.state.global_step})
    print(f"adapter saved to {adapter_dir}")
    print(f"summary written to {out}")


if __name__ == "__main__":
    main()
