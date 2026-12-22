"""Resumable evaluation. Re-run the same command/name to continue.
A durable checkpoint is written after every complete workflow case.
Use a NEW --name for a different experiment. --reuse-legacy is an explicit
opt-in to import a matching completed report produced by the older script.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from resolveai.agent import Agent
from resolveai.config import DATA_DIR, RESULTS_DIR, ROOT
from resolveai.evaluation import markdown_table, run_case, summarize
from resolveai.inference import make_backend
from resolveai.prompts import build_system_prompt
from resume_utils import (artifact_identity, atomic_json, atomic_text, digest,
                          file_digest, read_json, read_jsonl, versions)


def load_cases(paths):
    cases = []
    for path in paths:
        for case in read_jsonl(path):
            case.setdefault("case_id", f"{Path(path).stem}-{len(cases)}")
            cases.append(case)
    return cases


def verify_rows(rows, cases):
    expected = [c["case_id"] for c in cases]
    ids = [r["case_id"] for r in rows]
    if len(ids) > len(expected) or ids != expected[:len(ids)]:
        raise SystemExit("Checkpoint case IDs do not match the ordered evaluation dataset.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="+", default=[str(DATA_DIR / "processed" / "dev_generated.jsonl")])
    ap.add_argument("--backend", default="rules", choices=["rules", "transformers", "llamacpp"])
    ap.add_argument("--model-id")
    ap.add_argument("--adapter")
    ap.add_argument("--gguf")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--few-shot", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--reuse-legacy", action="store_true",
                    help="reuse a matching completed OLD report; only if original settings/data are unchanged")
    args = ap.parse_args()

    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if args.few_shot < 0:
        ap.error("--few-shot cannot be negative")
    if Path(args.name).name != args.name or args.name in (".", ".."):
        ap.error("--name must be a single directory name")
    for path in args.cases:
        if "test" in Path(path).name.lower() and not args.allow_test:
            raise SystemExit(f"{path} looks like a test file. Use --allow-test only for the frozen final evaluation.")

    cases = load_cases(args.cases)
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases or len({c["case_id"] for c in cases}) != len(cases):
        raise SystemExit("Evaluation requires nonempty cases with unique case IDs.")

    few_shot = None
    if args.few_shot:
        examples = read_json(DATA_DIR / "processed" / "few_shot.json")
        if len(examples) < args.few_shot:
            raise SystemExit("Not enough few-shot examples.")
        few_shot = examples[:args.few_shot]
    system_prompt = build_system_prompt(few_shot)
    model_id = args.model_id
    adapter = args.adapter
    gguf = args.gguf
    if args.backend == "transformers":
        model_id = model_id or os.getenv("RESOLVEAI_MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507")
        adapter = adapter or os.getenv("RESOLVEAI_ADAPTER_PATH") or None
    elif args.backend == "llamacpp":
        gguf = gguf or os.getenv("RESOLVEAI_GGUF_PATH") or None

    settings = {
        "schema": 1, "backend": args.backend, "model_id": model_id, "adapter": adapter,
        "gguf": gguf, "few_shot": args.few_shot, "load_in_4bit": not args.no_4bit,
        "case_digest": digest(cases), "system_prompt_digest": digest(system_prompt),
        "case_ids": [c["case_id"] for c in cases],
        "code": {p.relative_to(ROOT).as_posix(): file_digest(p) for p in
                 sorted((ROOT / "resolveai").glob("*.py")) + [ROOT / "configs/policies.yaml"]},
        "versions": versions("torch", "transformers", "peft", "bitsandbytes", "llama-cpp-python"),
        "model_artifact": artifact_identity(model_id),
        "adapter_artifact": artifact_identity(adapter),
        "gguf_artifact": artifact_identity(gguf),
        "gguf_repo": os.getenv("RESOLVEAI_GGUF_REPO"),
        "gguf_file": os.getenv("RESOLVEAI_GGUF_FILE"),
    }
    # Save package versions and backend settings, but never authentication tokens.
    signature = digest(settings)
    out = RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint.json"
    summary_path = out / "summary.json"
    rows_path = out / "cases.jsonl"
    state = {"signature": signature, "settings": settings, "results": [],
             "elapsed_seconds": 0.0, "legacy_imported": False}

    if checkpoint.exists():
        state = read_json(checkpoint)
        if state.get("signature") != signature:
            raise SystemExit("Run settings/data/code differ from checkpoint. Use a NEW --name; old results preserved.")
        verify_rows(state["results"], cases)
    elif summary_path.exists() or rows_path.exists():
        if not args.reuse_legacy:
            raise SystemExit(f"Old report exists in {out}. Use a new --name or --reuse-legacy if unchanged.")
        if not (summary_path.exists() and rows_path.exists()):
            raise SystemExit("Old report incomplete. Use a new --name.")
        old = read_json(summary_path)
        run = old["run"]
        keys = {"backend": args.backend, "model_id": model_id, "adapter": adapter,
                "gguf": gguf, "few_shot": args.few_shot}
        if (old["cases"] != len(cases) or any(run.get(k) != v for k, v in keys.items())
                or args.no_4bit or args.allow_test):
            raise SystemExit("Old report settings mismatch or cannot be safely imported. Use a new --name.")
        if [Path(p).resolve() for p in run["case_files"]] != [Path(p).resolve() for p in args.cases]:
            raise SystemExit("Old report case file paths differ. Use a new --name.")
        rows = read_jsonl(rows_path)
        verify_rows(rows, cases)
        if len(rows) != len(cases):
            raise SystemExit("Old report not complete. Use a new --name.")
        state.update(results=rows, elapsed_seconds=float(run.get("minutes", 0)) * 60,
                     legacy_imported=True)
        print("Imported completed legacy report on explicit request. Original file contents/settings cannot be fully verified.", flush=True)
        atomic_json(checkpoint, state)
    else:
        atomic_json(checkpoint, state)

    results = state["results"]
    already_complete = len(results) == len(cases) and summary_path.exists()
    print(f"Resume: {len(results)}/{len(cases)} completed; {len(cases)-len(results)} remaining.", flush=True)

    if len(results) < len(cases):
        started = time.monotonic()
        elapsed_before = state["elapsed_seconds"]
        backend = make_backend(args.backend, model_id=model_id, adapter_path=adapter,
                               gguf_path=gguf, load_in_4bit=not args.no_4bit)
        agent = Agent(backend, system_prompt=system_prompt)

        for case in cases[len(results):]:
            row = run_case(agent, case)
            if row["case_id"] != case["case_id"]:
                raise RuntimeError("Evaluator returned a different case ID.")
            results.append(row)
            state["elapsed_seconds"] = elapsed_before + time.monotonic() - started
            atomic_json(checkpoint, state)
            # Also keep a readable partial file for show_failures.py.
            atomic_text(rows_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
            ok = sum(r["success"] for r in results)
            print(f"{len(results)}/{len(cases)} cases, {ok} successful so far (checkpoint saved)", flush=True)
    else:
        print("Already complete. No model loading or inference needed.", flush=True)

    summary = summarize(results)
    summary["run"] = {
        "name": args.name, "backend": args.backend, "model_id": model_id,
        "adapter": adapter, "gguf": gguf, "few_shot": args.few_shot,
        "load_in_4bit": not args.no_4bit, "case_files": args.cases,
        "minutes": round(state["elapsed_seconds"]/60, 1),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "signature": signature, "legacy_imported": state["legacy_imported"],
    }
    atomic_text(rows_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    report = markdown_table(args.name, summary)
    atomic_text(out / "report.md", report)
    atomic_json(summary_path, summary)
    print("\n" + report)

    if args.allow_test and not already_complete:
        with open(RESULTS_DIR / "test_runs.log", "a", encoding="utf-8") as log:
            log.write(f"{summary['run']['finished']}  {args.name}  {args.cases}\n")


if __name__ == "__main__":
    main()
