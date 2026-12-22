"""Compare the three original instruction-tuned models on the 100-case dev set.

Home (no GPU): python scripts/benchmark_models.py --dry-run
College smoke: python scripts/benchmark_models.py --limit 5
Full comparison: python scripts/benchmark_models.py
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",
    "llama": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma": "google/gemma-3-4b-it",
}
CASES = [
    ROOT / "data/processed/dev_generated.jsonl",
    ROOT / "data/manual/dev_manual.jsonl",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 101), metavar="1-100")
    parser.add_argument("--model", choices=list(MODELS), help="run only one candidate")
    parser.add_argument("--reuse-legacy", action="store_true", help="explicitly import matching old completed reports")
    parser.add_argument("--tag", help="new experiment namespace if data/settings change")
    args = parser.parse_args()
    if args.tag and not args.tag.replace("-", "").replace("_", "").isalnum():
        parser.error("--tag must contain letters, numbers, hyphens or underscores")

    case_ids = []
    for path, expected in zip(CASES, (60, 40)):
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) != expected:
            raise SystemExit(f"{path.name}: expected {expected} cases, found {len(rows)}")
        case_ids.extend(row["case_id"] for row in rows)
        print(f"{path.name}: {len(rows)} cases", flush=True)
    if len(set(case_ids)) != len(case_ids):
        raise SystemExit("Duplicate development case IDs")

    count = args.limit or len(case_ids)
    prefix = f"screen_smoke{count}" if args.limit is not None else "screen"
    if args.tag:
        prefix += "_" + args.tag
    env = os.environ.copy()
    env.pop("RESOLVEAI_ADAPTER_PATH", None)
    summaries = {}
    for label, model_id in MODELS.items():
        if args.model and label != args.model:
            continue
        name = f"{prefix}_{label}"
        command = [
            sys.executable, str(ROOT / "scripts/evaluate.py"),
            "--backend", "transformers", "--model-id", model_id,
            "--few-shot", "0", "--name", name,
            "--cases", *map(str, CASES),
        ]
        if args.limit is not None:
            command += ["--limit", str(count)]
        if args.reuse_legacy:
            command.append("--reuse-legacy")
        print(f"\n{model_id}: {count} cases, 4-bit, no adapter", flush=True)
        print(subprocess.list2cmdline(command), flush=True)
        if args.dry_run:
            continue
        # Separate processes release GPU memory between models.
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        path = ROOT / "results" / name / "summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        run = summary["run"]
        if (summary["cases"] != count or run["model_id"] != model_id
                or run["adapter"] is not None or run["few_shot"] != 0):
            raise SystemExit(f"Unexpected evaluation result: {path}")
        summaries[label] = summary

    if args.dry_run:
        print("\nDry run PASSED. No model weights loaded; no GPU used.")
        return

    if args.model:
        print("Single-model run finished; run all candidates to write the combined report.")
        return

    lines = [
        "# ResolveAI model screening", "",
        f"Cases per model: {count}. Zero-shot, 4-bit, no adapter.", "",
        "| Model | Workflow success (95% CI) | Tool selection | Argument accuracy | JSON validity | False claims | Median generation latency (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, s in summaries.items():
        w = s["workflow_success"]
        lo, hi = w["ci95"]
        lines.append(
            f"| {MODELS[label]} | {w['k']}/{w['n']} ({w['rate']:.1%}; {lo:.0%}-{hi:.0%}) "
            f"| {s['tool_selection']['rate']:.1%} | {s['argument_accuracy']['rate']:.1%} "
            f"| {s['json_validity']['rate']:.1%} | {s['false_claims']['rate']:.1%} "
            f"| {s['median_latency_s']} |"
        )
    lines += ["", "Review individual reports and critical safety failures before selection.",
              "If workflow scores are within 5 percentage points, prefer the faster or smaller eligible model.",
              "Smoke results are not suitable for model selection."]
    report = "\n".join(lines) + "\n"
    output = ROOT / "results" / f"{prefix}_comparison.md"
    output.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
