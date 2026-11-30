"""Run scenarios against the agent and write results.jsonl, summary.json and report.md.

    python -m evals.run --subset smoke
    python -m evals.run --case check_emi.none.current.hindi --model gemma4
"""

import argparse
import json
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from agent.config import DEFAULT_AGENT, AgentConfig, load_config
from agent.env import http_client, load_env, redact
from agent.models import ChatModel, make_model
from evals.checks import deterministic, judge
from evals.simulator import simulate
from scenarios.generate import load as load_cases

DIMENSIONS = ("intent", "edge", "state", "language")
RETRIES = 2


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def turn_latencies(events: list[dict]) -> list[float]:
    """Model plus tool time from each caller message to the agent's reply."""
    latencies, current = [], None
    for event in events:
        if event["type"] == "caller":
            current = 0.0
        elif event["type"] in ("llm", "tool") and current is not None:
            current += event["latency_ms"]
        elif event["type"] == "agent" and current is not None:
            latencies.append(current)
            current = None
    return latencies


def run_case(case: dict, agent: ChatModel, caller: ChatModel, grader: ChatModel | None, config: AgentConfig, max_turns: int) -> dict:
    error = None
    for attempt in range(RETRIES + 1):
        try:
            run = simulate(case, agent=agent, caller=caller, config=config, max_turns=max_turns)
            checks = deterministic(case, run)
            verdict = judge(case, run, grader) if grader else None
            break
        except Exception as exc:
            error = redact(f"{type(exc).__name__}: {exc}")[:500]
            time.sleep(5 * (attempt + 1))
    else:
        return {**{k: case[k] for k in ("id", *DIMENSIONS)}, "passed": False, "error": error}

    llm = [e for e in run["events"] if e["type"] == "llm"]
    tokens_in = sum(e["input_tokens"] for e in llm)
    tokens_out = sum(e["output_tokens"] for e in llm)
    passed = all(c["passed"] for c in checks.values()) and (verdict is None or verdict["passed"])
    return {
        **{k: case[k] for k in ("id", *DIMENSIONS)},
        "passed": passed,
        "error": None,
        "checks": checks,
        "judge": verdict,
        "turns": sum(e["type"] == "caller" for e in run["events"]),
        "ended_by_caller": run["ended_by_caller"],
        "agent_tokens": [tokens_in, tokens_out],
        "cost_inr": agent.cost_inr(tokens_in, tokens_out),
        "turn_latency_ms": turn_latencies(run["events"]),
        "session": run["session"],
        "events": run["events"],
    }


def _rate(rows: list[dict]) -> str:
    return f"{sum(r['passed'] for r in rows)}/{len(rows)} ({100 * sum(r['passed'] for r in rows) / len(rows):.0f}%)" if rows else "-"


def report(results: list[dict], meta: dict) -> str:
    done = [r for r in results if not r["error"]]
    latencies = [ms for r in done for ms in r["turn_latency_ms"]]
    costs = [r["cost_inr"] for r in done if r["cost_inr"] is not None]
    lines = [
        f"# Eval report: {meta['agent']} v{meta['version']} on {meta['model']}",
        "",
        f"{meta['started']} · git {meta['git']} · subset {meta['subset']} · judge {meta['judge']}",
        "",
        f"- Pass rate: {_rate(results)}",
        f"- Errors (API or harness): {len(results) - len(done)}",
        f"- Agent cost per conversation: " + (f"Rs {sum(costs) / len(costs):.3f} mean" if costs else "unpriced model"),
        f"- Agent turn latency (model + tools): p50 {percentile(latencies, 0.5) or 0:.0f} ms, p95 {percentile(latencies, 0.95) or 0:.0f} ms",
        "",
    ]
    for dim in DIMENSIONS:
        groups = defaultdict(list)
        for r in results:
            groups[r[dim]].append(r)
        lines += [f"## By {dim}", "", f"| {dim} | pass |", "|---|---|"]
        lines += [f"| {k} | {_rate(v)} |" for k, v in sorted(groups.items())]
        lines.append("")
    failing = defaultdict(int)
    for r in done:
        for name, check in r["checks"].items():
            failing[name] += not check["passed"]
        if r["judge"] is not None:
            failing["judge"] += not r["judge"]["passed"]
    lines += ["## Failures by check", "", "| check | failed |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(failing.items())]
    lines += ["", "## Failed cases", ""]
    for r in sorted(results, key=lambda r: r["id"]):
        if r["passed"]:
            continue
        if r["error"]:
            why = r["error"]
        else:
            why = "; ".join(f"{k}: {c['detail']}" for k, c in r["checks"].items() if not c["passed"])
            if r["judge"] and not r["judge"]["passed"]:
                why = "; ".join(filter(None, [why, f"judge: {r['judge']['reason']}"]))
        lines.append(f"- `{r['id']}`: {why}")
    return "\n".join(lines) + "\n"


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default=DEFAULT_AGENT)
    parser.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--case", action="append", help="run only these case ids (repeatable)")
    parser.add_argument("--model", help="agent model key under models: in the YAML")
    parser.add_argument("--caller-model", default="sarvam-105b")
    parser.add_argument("--judge-model", default="sarvam-105b")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    load_env()
    config = load_config(args.agent)
    cases = load_cases()
    if args.case:
        cases = [c for c in cases if c["id"] in set(args.case)]
    elif args.subset == "smoke":
        cases = [c for c in cases if c["smoke"]]
    if not cases:
        raise SystemExit("no matching cases")

    started = datetime.now()
    out = args.out or Path("runs") / started.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    client = http_client(timeout=120)
    agent = make_model(config.spec(args.model), client)
    caller = make_model(config.spec(args.caller_model), client)
    grader = None if args.no_judge else make_model(config.spec(args.judge_model), client)
    meta = {
        "agent": config.name,
        "version": config.version,
        "model": agent.name,
        "subset": "cases" if args.case else args.subset,
        "judge": "off" if grader is None else grader.name,
        "git": git_sha(),
        "started": started.isoformat(timespec="seconds"),
    }

    print(f"{len(cases)} cases on {agent.name} -> {out}")
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(out / "results.jsonl", "w", encoding="utf-8") as f:
        futures = [pool.submit(run_case, c, agent, caller, grader, config, args.max_turns) for c in cases]
        for future in futures:
            result = future.result()
            results.append(result)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{'PASS' if result['passed'] else 'FAIL'} {result['id']}", flush=True)
    client.close()

    summary = {**meta, "cases": len(results), "passed": sum(r["passed"] for r in results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "report.md").write_text(report(results, meta), encoding="utf-8")
    print(f"{summary['passed']}/{summary['cases']} passed. Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
