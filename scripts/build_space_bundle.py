"""Assemble a folder you can upload as a Hugging Face Space (CPU, GGUF model pulled from the Hub).

    python scripts/build_space_bundle.py --gguf-repo your-username/ResolveLM-GGUF
    python scripts/publish_to_hub.py --repo-id your-username/ResolveAI-demo --repo-type space --folder outputs/space --public

If the GGUF repo is private, add HF_TOKEN as a Space secret.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SPACE_README = """---
title: ResolveAI
emoji: 🛒
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# ResolveAI demo

Order-support assistant running a fine-tuned small model (quantized GGUF) with a policy-checked tool runtime.
Everything is synthetic: no real orders, payments or customers.
"""

SPACE_REQUIREMENTS = """pydantic>=2.5
pyyaml>=6.0
huggingface_hub>=0.23
--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
llama-cpp-python
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-repo", required=True)
    ap.add_argument("--gguf-file", default="resolvelm-q4_k_m.gguf")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "space"))
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    shutil.copy(ROOT / "app.py", out / "app.py")
    shutil.copytree(ROOT / "resolveai", out / "resolveai", ignore=shutil.ignore_patterns("__pycache__"))
    (out / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "policies.yaml", out / "configs" / "policies.yaml")

    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    (out / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")

    # Space variables are set in the Space settings; this file just reminds you which ones.
    (out / "SPACE_VARIABLES.txt").write_text(
        "Set these in the Space settings (Variables):\n"
        "RESOLVEAI_BACKEND=llamacpp\n"
        f"RESOLVEAI_GGUF_REPO={args.gguf_repo}\n"
        f"RESOLVEAI_GGUF_FILE={args.gguf_file}\n"
        "Add HF_TOKEN as a Secret only if the GGUF repo is private.\n",
        encoding="utf-8",
    )
    print(f"Space bundle written to {out}")
    print((out / "SPACE_VARIABLES.txt").read_text())


if __name__ == "__main__":
    main()
