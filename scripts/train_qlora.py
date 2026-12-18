"""QLoRA supervised fine-tuning.

    python scripts/train_qlora.py                      # full run using configs/train.yaml
    python scripts/train_qlora.py --max-steps 10       # quick smoke test, no checkpoints
    python scripts/train_qlora.py --model-id Qwen/Qwen2.5-1.5B-Instruct --output-dir outputs/small

Loss is computed on the assistant's JSON only (prompt/completion format).
"""
import argparse
import inspect
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resolveai.config import ROOT, load_yaml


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
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    model_id = args.model_id or cfg["model_id"]
    output_dir = Path(args.output_dir or cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    smoke = args.max_steps > 0

    import torch
    import transformers
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer
    import peft
    import trl

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Use a Colab/Kaggle GPU runtime or a machine with an NVIDIA GPU.")

    set_seed(cfg["seed"])
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"model: {model_id} | dtype: {dtype} | smoke test: {smoke}")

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
        return len(tokenizer(text)["input_ids"]) <= max_length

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
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **load_kwargs)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs)
    model.config.use_cache = False

    lora = LoraConfig(
        r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"], bias="none", task_type="CAUSAL_LM")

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
        save_strategy="no" if smoke else "steps",
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        completion_only_loss=True,
        seed=cfg["seed"],
        report_to=args.report_to,
    ))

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

    started = time.time()
    trainer.train()
    minutes = (time.time() - started) / 60

    adapter_dir = output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    summary = {
        "model_id": model_id, "smoke_test": smoke, "seed": cfg["seed"],
        "train_examples": len(data["train"]), "val_examples": len(data["validation"]),
        "trainable_parameters": trainable, "total_parameters": total,
        "train_minutes": round(minutes, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "final_eval": None if smoke else trainer.evaluate(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__, "trl": trl.__version__},
        "config": cfg,
    }
    out = ROOT / "results" / ("train_summary_smoke.json" if smoke else "train_summary.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"adapter saved to {adapter_dir}")
    print(f"summary written to {out}")


if __name__ == "__main__":
    main()
