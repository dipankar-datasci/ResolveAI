"""QLoRA supervised fine-tuning.

    python scripts/train_qlora.py                      # full run using configs/train.yaml
    python scripts/train_qlora.py --max-steps 10       # quick smoke test with checkpoints
    python scripts/train_qlora.py --model-id Qwen/Qwen2.5-1.5B-Instruct --output-dir outputs/small

Loss is computed on the assistant's JSON only (prompt/completion format).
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

    TRL and transformers rename arguments now and then (max_seq_length -> max_length,
    evaluation_strategy -> eval_strategy), so known aliases are mapped before filtering.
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
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    import peft
    import trl

    if not torch.cuda.is_available():
        raise SystemExit("No GPU available through PyTorch CUDA/HIP. Activate the correct environment and check the GPU.")

    set_seed(cfg["seed"])
    use_bf16 = torch.version.hip is None and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"model: {model_id} | dtype: {dtype} | smoke test: {smoke}")

    # A run is identified by its data, model and training settings.
    settings = {
        "schema": 1, "model_id": model_id, "model_artifact": artifact_identity(model_id),
        "config": cfg, "max_steps": args.max_steps, "save_steps": save_every,
        "report_to": args.report_to, "dtype": str(dtype), "hip": torch.version.hip,
        "data": {k: file_digest(ROOT / cfg[k]) for k in ("train_file", "val_file")},
        "script_sha256": file_digest(__file__),
        "versions": versions("torch", "transformers", "peft", "trl", "bitsandbytes",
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
        if path.is_dir() and not valid_trainer_checkpoint(path):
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
            atomic_json(path / "checkpoint_complete.json", {"step": state.global_step})
            print(f"Full training checkpoint saved: {path}", flush=True)
            return control

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    data = load_dataset("json", data_files={
        "train": str(ROOT / cfg["train_file"]), "validation": str(ROOT / cfg["val_file"])})
    keep = {"prompt", "completion"}
    data = data.remove_columns([c for c in data["train"].column_names if c not in keep])

    # Drop (do not truncate) anything that would not fit, and report how many.
    max_length = cfg["max_length"]

    def fits(example):
        text = tokenizer.apply_chat_template(example["prompt"] + example["completion"], tokenize=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"]) <= max_length

    before = {k: len(v) for k, v in data.items()}
    data = data.filter(fits)
    for split in data:
        print(f"{split}: kept {len(data[split])} of {before[split]} examples (max_length={max_length})")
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

    train_args = SFTConfig(**accepted(
        SFTConfig,
        output_dir=str(output_dir),
        max_length=max_length,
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
        completion_only_loss=True,
        seed=cfg["seed"],
        report_to=args.report_to,
    ))

    if getattr(train_args, "completion_only_loss", None) is not True:
        raise SystemExit("Installed TRL does not expose completion_only_loss=True; check library compatibility.")
    trainer = SFTTrainer(**accepted(
        SFTTrainer,
        model=model,
        args=train_args,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        processing_class=tokenizer,
        peft_config=lora,
    ))
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    trainer.add_callback(DurableCheckpointCallback())
    started = time.time()
    trainer.train(resume_from_checkpoint=str(latest) if latest else None)
    minutes = (time.time() - started) / 60

    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "model_id": model_id, "smoke_test": smoke, "seed": cfg["seed"],
        "train_examples": len(data["train"]), "val_examples": len(data["validation"]),
        "trainable_parameters": trainable, "total_parameters": total,
        "train_minutes_this_invocation": round(minutes, 1),
        "resumed_from": str(latest) if latest else None,
        "save_steps": save_every, "global_step": trainer.state.global_step,
        "run_signature": signature,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "final_eval": None if smoke else trainer.evaluate(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__, "trl": trl.__version__},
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
