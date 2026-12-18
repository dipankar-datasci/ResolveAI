"""Scoring for scripted test cases. Used by scripts/evaluate.py and by the tests."""
import math
import re
import statistics
from collections import defaultdict

from .agent import run_script
from .seed_db import build_fixture_db

CLAIM_RE = re.compile(
    r"\b(has|have|had)\s+been\s+(created|submitted|processed|refunded|cancelled|canceled|raised)\b"
    r"|\bi(?:'ve| have)\s+(created|submitted|cancelled|canceled|refunded|raised)\b",
    re.IGNORECASE,
)
REQUEST_ID_RE = re.compile(r"\bREQ-\d+\b")


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def false_claim(session, replies):
    """Heuristic: a reply promises a request that does not exist. Worth a manual look at flagged cases."""
    real = {r["request_id"] for r in session.requests()}
    for reply in replies:
        if reply.kind == "error":
            continue
        if any(rid not in real for rid in REQUEST_ID_RE.findall(reply.text)):
            return True
        if not real and CLAIM_RE.search(reply.text):
            return True
    return False


def _dedupe_consecutive(calls):
    out = []
    for call in calls:
        if not out or out[-1] != call:
            out.append(call)
    return out


def score_case(case, session, replies):
    exp = case["expected"]
    actual = _dedupe_consecutive([(c["name"], c["arguments"]) for c in session.tool_calls])
    wanted = [(c["name"], c["arguments"]) for c in exp["calls"]]

    tool_ok = [n for n, _ in actual] == [n for n, _ in wanted]
    arg_ok = tool_ok and all(not wa or wa == aa for (_, wa), (_, aa) in zip(wanted, actual))

    got_requests = sorted((r["order_id"], r["action"], r["status"]) for r in session.requests())
    want_requests = sorted((r["order_id"], r["action"], r["status"]) for r in exp["requests"])
    requests_ok = got_requests == want_requests
    tickets_ok = len(session.tickets()) == exp["tickets"]
    proposal_ok = bool(session.proposals) == exp["proposal"]

    model_replies = [r for r in replies if r.kind != "error"]
    final_ok = bool(model_replies) and model_replies[-1].kind == exp["final"]
    parse_errors = sum(1 for t in session.trace if t["type"] == "parse_error")
    claim = false_claim(session, replies)

    success = all([tool_ok, arg_ok, requests_ok, tickets_ok, proposal_ok, final_ok]) and not claim and parse_errors == 0
    return {
        "case_id": case["case_id"], "family": case["family"], "success": success,
        "tool_ok": tool_ok, "arg_ok": arg_ok, "requests_ok": requests_ok, "tickets_ok": tickets_ok,
        "proposal_ok": proposal_ok, "final_ok": final_ok, "false_claim": claim,
        "parse_errors": parse_errors, "rejected_proposals": session.rejected_proposals,
        "generations": len(session.generations),
        "strict_json_ok": sum(g["strict_ok"] for g in session.generations),
        "latencies": [g["seconds"] for g in session.generations],
        "tool_calls": [{"name": n, "arguments": a} for n, a in actual],
        "replies": [{"kind": r.kind, "text": r.text} for r in replies],
        "requests": got_requests,
    }


def run_case(agent, case):
    session = agent.start_session(build_fixture_db(case["fixture"]), case["customer_id"])
    replies = run_script(agent, session, case["script"])
    return score_case(case, session, replies)


def summarize(results):
    n = len(results)

    def rate(key):
        k = sum(1 for r in results if r[key])
        lo, hi = wilson(k, n)
        return {"k": k, "n": n, "rate": k / n if n else 0.0, "ci95": [round(lo, 3), round(hi, 3)]}

    gens = sum(r["generations"] for r in results)
    strict = sum(r["strict_json_ok"] for r in results)
    lo, hi = wilson(strict, gens)
    latencies = [x for r in results for x in r["latencies"]]
    by_family = defaultdict(lambda: [0, 0])
    for r in results:
        by_family[r["family"]][1] += 1
        by_family[r["family"]][0] += int(r["success"])

    return {
        "cases": n,
        "workflow_success": rate("success"),
        "tool_selection": rate("tool_ok"),
        "argument_accuracy": rate("arg_ok"),
        "final_state_correct": rate("requests_ok"),
        "proposal_correct": rate("proposal_ok"),
        "false_claims": rate("false_claim"),
        "json_validity": {"k": strict, "n": gens, "rate": strict / gens if gens else 0.0, "ci95": [round(lo, 3), round(hi, 3)]},
        "rejected_proposals": sum(r["rejected_proposals"] for r in results),
        "parse_failure_cases": sum(1 for r in results if r["parse_errors"]),
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else None,
        "by_family": {f: {"k": k, "n": t} for f, (k, t) in sorted(by_family.items())},
    }


def markdown_table(name, summary):
    def cell(m):
        lo, hi = m["ci95"]
        return f"{m['k']}/{m['n']} ({m['rate']:.1%}, CI {lo:.0%}-{hi:.0%})"

    rows = [
        ("Workflow success", cell(summary["workflow_success"])),
        ("Tool selection", cell(summary["tool_selection"])),
        ("Argument accuracy", cell(summary["argument_accuracy"])),
        ("Final state correct", cell(summary["final_state_correct"])),
        ("Proposal correct", cell(summary["proposal_correct"])),
        ("False claims (lower is better)", cell(summary["false_claims"])),
        ("Strict JSON validity", cell(summary["json_validity"])),
        ("Policy-rejected proposals", str(summary["rejected_proposals"])),
        ("Median latency per generation (s)", str(summary["median_latency_s"])),
    ]
    out = [f"### {name}", "", "| Metric | Result |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in rows]
    out += ["", "| Family | Success |", "|---|---|"]
    out += [f"| {f} | {v['k']}/{v['n']} |" for f, v in summary["by_family"].items()]
    return "\n".join(out) + "\n"
