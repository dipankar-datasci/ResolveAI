"""Build a standalone ResolveAI Gradio Space from the current local project.
Run from the ResolveAI repository root. Does not upload or alter source files.
"""
from pathlib import Path
import argparse
import shutil
import ast

BACKEND = '''"""ZeroGPU-only inference backend: SQLite and agent state stay on the CPU host."""
import spaces  # import before torch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_ID = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_ID = "iamdipankar/ResolveLM-Qwen3-4B-QLoRA"

# Startup placement on ZeroGPU uses CUDA emulation. Real GPU allocation happens
# when the decorated function is called. Use BF16 instead of bitsandbytes NF4.
_tokenizer = AutoTokenizer.from_pretrained(BASE_ID, token=False)
_model = AutoModelForCausalLM.from_pretrained(
    BASE_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True,
    attn_implementation="sdpa", token=False,
)
_model = PeftModel.from_pretrained(_model, ADAPTER_ID, token=False, torch_device="cpu")
_model.eval()
_model.to("cuda")
print(f"Loaded base {BASE_ID} with adapter {ADAPTER_ID} (BF16)", flush=True)

@spaces.GPU(duration=30)
@torch.inference_mode()
def _generate(messages, temperature=0.0):
    prompt = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = _tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    options = {"max_new_tokens": 256, "pad_token_id": _tokenizer.eos_token_id,
               "do_sample": temperature > 0}
    if temperature > 0:
        options.update(temperature=temperature, top_p=0.95)
    output = _model.generate(**inputs, **options)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return _tokenizer.decode(new_tokens, skip_special_tokens=True,
                             clean_up_tokenization_spaces=False).strip()

class ZeroGPUBackend:
    name = "zerogpu"

    def generate(self, messages, temperature=0.0):
        return _generate(messages, temperature)


def make_backend(kind="zerogpu"):
    if kind != "zerogpu":
        raise ValueError("This deployment only supports the ZeroGPU backend")
    return ZeroGPUBackend()
'''

README = '''---
title: ResolveAI
emoji: 🛒
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
pinned: false
license: mit
short_description: Policy-checked customer support with a fine-tuned model
---

# ResolveAI

An e-commerce customer support research demo using the [ResolveLM QLoRA adapter](https://huggingface.co/iamdipankar/ResolveLM-Qwen3-4B-QLoRA) and Qwen3-4B-Instruct-2507. The interactive store contains 100 synthetic customers and 1,000 synthetic orders. All customers, orders and payments are synthetic. No real transactions are performed. Do not enter personal information.

The agent uses structured actions and server-side policy checks, with explicit confirmation for cancellation, replacement and refund requests. It can still misinterpret customer intent or generate unsupported claims; it is not production-ready.

[Source code and experiment reports](https://github.com/dipankar-datasci/ResolveAI)

The original NF4 evaluation achieved 109/120 (90.83%) held-out workflow success. This deployment loads the same adapter with a BF16 base rather than NF4 and requires separate verification. ZeroGPU requests can queue or exceed daily usage limits.
'''

REQUIREMENTS = '''torch==2.9.1
transformers==5.27.1
peft==0.22.0
accelerate==1.16.0
pydantic>=2.5,<3
PyYAML>=6,<7
safetensors
'''

RUNTIME_FILES = ('__init__.py','actions.py','agent.py','config.py','db.py','expert.py',
                 'inference.py','policies.py','prompts.py','schema.sql','seed_db.py',
                 'tools.py','util.py','sandbox.py','sandbox_ui.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='.', help='ResolveAI project root')
    parser.add_argument('--out', default='outputs/space_zerogpu', help='New deployment directory, relative to root')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    out = (root / args.out).resolve()
    if out.exists():
        raise SystemExit(f'Destination already exists: {out}. Choose a new --out; nothing overwritten.')
    if not (root / 'app.py').is_file():
        raise SystemExit('Run this script from the ResolveAI project root.')
    app = (root / 'app.py').read_text(encoding='utf-8-sig')
    substitutions = (
        ('import gradio as gr', 'import spaces  # ZeroGPU initialization before Gradio or torch\nimport gradio as gr'),
        ('from resolveai.inference import make_backend', 'from resolveai.zerogpu_backend import make_backend'),
        ('BACKEND_KIND = os.getenv("RESOLVEAI_BACKEND", "rules")', 'BACKEND_KIND = "zerogpu"'),
    )
    for before, after in substitutions:
        if app.count(before) != 1:
            raise SystemExit(f'Unexpected app.py layout; missing or ambiguous: {before}. No files written.')
        app = app.replace(before, after, 1)
    # Make landing text explicit that this is a model demo, not real support.
    if 'Do not enter personal data' not in app:
        app = app.replace('Sandbox store · Synthetic data only', 'Sandbox store · Synthetic data only · Do not enter personal data')
    ast.parse(app)
    ast.parse(BACKEND)
    paths = [Path('configs/policies.yaml'), *[Path('resolveai') / name for name in RUNTIME_FILES]]
    for path in paths:
        if not (root / path).is_file():
            raise SystemExit(f'Missing required file: {path}. No files written.')
    license_path = root / 'LICENSE'
    if not license_path.is_file() or not license_path.read_text(encoding='utf-8-sig').startswith('MIT License'):
        raise SystemExit('Expected the original MIT LICENSE. Review the Space license before generating.')
    out.mkdir(parents=True)
    (out / 'app.py').write_text(app, encoding='utf-8')
    (out / 'README.md').write_text(README, encoding='utf-8')
    (out / 'requirements.txt').write_text(REQUIREMENTS, encoding='utf-8')
    shutil.copyfile(license_path, out / 'LICENSE')
    for path in paths:
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, out / path)
    (out / 'resolveai/zerogpu_backend.py').write_text(BACKEND, encoding='utf-8')
    for path in sorted(out.rglob('*.py')):
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    print(f'Deployment bundle built: {out}')
    print('Python syntax checks PASSED (no GPU inference performed).')
    print('Review these files before uploading:')
    for path in sorted(out.rglob('*')):
        if path.is_file():
            print('  ', path.relative_to(out))
    print('No local weights, datasets, credentials, test cases or training checkpoints copied.')


if __name__ == '__main__':
    main()
