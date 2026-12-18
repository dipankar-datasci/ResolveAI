"""Merge the LoRA adapter into the full-precision base model.

    python scripts/merge_model.py --adapter outputs/resolvelm-qlora/adapter --out outputs/resolvelm-merged

The base is loaded in bf16/fp16 (not 4-bit) so the merged weights are clean.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", help="cpu works if you have ~16 GB RAM; use cuda if you have the VRAM")
    ap.add_argument("--check", action="store_true", help="generate once with the merged model as a sanity check")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) or args.device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype, device_map=args.device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype, device_map=args.device)

    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    print(f"merged model saved to {out}")

    if args.check:
        from resolveai.prompts import SYSTEM_PROMPT, wrap_customer
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": wrap_customer("where is my order ORD-1002?")}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        generated = model.generate(**inputs, max_new_tokens=120, do_sample=False)
        text = tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print("sample output:", text)
        json.loads(text)  # raises if the merged model does not return clean JSON
        print("output is valid JSON")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
