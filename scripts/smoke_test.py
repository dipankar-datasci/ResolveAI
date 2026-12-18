"""Quick checks to run before the long steps.

    python scripts/smoke_test.py                      # no GPU needed: database, tools, agent loop
    python scripts/smoke_test.py --model              # loads the base model in 4-bit and asks for one JSON action
    python scripts/smoke_test.py --train              # 10 QLoRA steps on a tiny slice (needs data/processed/*)
    python scripts/smoke_test.py --gguf path.gguf     # loads a GGUF with llama.cpp and asks for one JSON action
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from resolveai.actions import ActionParseError, parse_action
from resolveai.agent import Agent
from resolveai.inference import RuleBackend, make_backend
from resolveai.prompts import SYSTEM_PROMPT, wrap_customer
from resolveai.seed_db import open_demo_db


def step(label):
    print(f"\n== {label}")


def check_runtime():
    step("database, tools and agent loop (rule-based stand-in)")
    agent = Agent(RuleBackend())
    session = agent.start_session(open_demo_db(), "CUS-001")
    reply = agent.handle_message(session, "please cancel ORD-1001")
    assert reply.kind == "confirm", reply
    reply = agent.confirm_pending(session, reply.pending.pending_id)
    print("reply:", reply.text)
    assert session.requests() and session.requests()[0]["status"] == "created"
    print("ok")


def ask_once(backend):
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": wrap_customer("where is my order ORD-1002?")}]
    text = backend.generate(messages)
    print("model output:", text)
    try:
        action = parse_action(text, strict=True)
        print("valid action:", action.action)
    except ActionParseError as exc:
        print("NOT a valid action (expected for an untrained model, but it should at least load and generate):", exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--model-id")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--gguf")
    args = ap.parse_args()

    check_runtime()

    if args.model:
        step("loading the base model in 4-bit")
        ask_once(make_backend("transformers", model_id=args.model_id))
    if args.gguf:
        step("loading the GGUF with llama.cpp")
        ask_once(make_backend("llamacpp", gguf_path=args.gguf))
    if args.train:
        step("10 training steps")
        cmd = [sys.executable, str(ROOT / "scripts" / "train_qlora.py"), "--max-steps", "10"]
        if args.model_id:
            cmd += ["--model-id", args.model_id]
        subprocess.run(cmd, check=True)

    print("\nsmoke test finished")


if __name__ == "__main__":
    main()
