"""Score a model on scripted cases.

    # sanity check of the harness itself (the rule-based stand-in should score ~100%)
    python scripts/evaluate.py --backend rules --name rules_standin

    # baselines and the fine-tuned model on the dev set
    python scripts/evaluate.py --backend transformers --name m0_zero_shot
    python scripts/evaluate.py --backend transformers --few-shot 3 --name m1_few_shot
    python scripts/evaluate.py --backend transformers --adapter outputs/resolvelm-qlora/adapter --name m2_finetuned
    python scripts/evaluate.py --backend llamacpp --gguf outputs/gguf/resolvelm-q4_k_m.gguf --name m3_gguf_q4

Results go to results/<name>/ (summary.json, cases.jsonl, report.md).
Test files are refused unless you pass --allow-test: run the test set once, at the very end.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resolveai.agent import Agent
from resolveai.config import DATA_DIR, RESULTS_DIR
from resolveai.evaluation import markdown_table, run_case, summarize
from resolveai.inference import make_backend
from resolveai.prompts import build_system_prompt


def load_cases(paths):
    cases = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    case = json.loads(line)
                    case.setdefault("case_id", f"{Path(path).stem}-{len(cases)}")
                    cases.append(case)
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=[str(DATA_DIR / "processed" / "dev_generated.jsonl")])
    ap.add_argument("--backend", default="rules", choices=["rules", "transformers", "llamacpp"])
    ap.add_argument("--model-id")
    ap.add_argument("--adapter")
    ap.add_argument("--gguf")
    ap.add_argument("--no-4bit", action="store_true", help="load the transformers model in bf16/fp16 instead of 4-bit")
    ap.add_argument("--few-shot", type=int, default=0, help="number of worked examples to add to the system prompt")
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()

    for path in args.cases:
        if "test" in Path(path).name.lower() and not args.allow_test:
            raise SystemExit(f"{path} looks like a test file. Run it once, at the end, with --allow-test.")

    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]

    few_shot = None
    if args.few_shot:
        examples = json.loads((DATA_DIR / "processed" / "few_shot.json").read_text(encoding="utf-8"))
        few_shot = examples[: args.few_shot]

    backend = make_backend(args.backend, model_id=args.model_id, adapter_path=args.adapter,
                           gguf_path=args.gguf, load_in_4bit=not args.no_4bit)
    agent = Agent(backend, system_prompt=build_system_prompt(few_shot))

    results = []
    started = time.time()
    for i, case in enumerate(cases, 1):
        results.append(run_case(agent, case))
        if i % 20 == 0 or i == len(cases):
            ok = sum(r["success"] for r in results)
            print(f"{i}/{len(cases)} cases, {ok} successful so far", flush=True)

    summary = summarize(results)
    summary["run"] = {
        "name": args.name, "backend": args.backend, "model_id": args.model_id, "adapter": args.adapter,
        "gguf": args.gguf, "few_shot": args.few_shot, "case_files": args.cases,
        "minutes": round((time.time() - started) / 60, 1), "finished": datetime.now().isoformat(timespec="seconds"),
    }

    out = RESULTS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / "cases.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = markdown_table(args.name, summary)
    (out / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)

    if args.allow_test:
        with open(RESULTS_DIR / "test_runs.log", "a", encoding="utf-8") as log:
            log.write(f"{summary['run']['finished']}  {args.name}  {args.cases}\n")


if __name__ == "__main__":
    main()
