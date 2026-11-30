"""Compare two eval runs case by case; exit 1 when regressions exceed the threshold.

    python -m evals.diff runs/base runs/head --max-regressions 2
"""

import argparse
import json
import sys
from pathlib import Path


def load(run_dir: Path) -> dict[str, dict]:
    with open(run_dir / "results.jsonl", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if not r.get("error")}


def why(result: dict) -> str:
    reasons = [f"{k}: {c['detail']}" for k, c in result.get("checks", {}).items() if not c["passed"]]
    if result.get("judge") and not result["judge"]["passed"]:
        reasons.append(f"judge: {result['judge']['reason']}")
    return "; ".join(reasons)


def diff(base: dict[str, dict], head: dict[str, dict]) -> tuple[str, int]:
    shared = sorted(base.keys() & head.keys())
    regressions = [i for i in shared if base[i]["passed"] and not head[i]["passed"]]
    fixes = [i for i in shared if not base[i]["passed"] and head[i]["passed"]]

    def rate(rows):
        return f"{sum(r['passed'] for r in rows)}/{len(rows)}" if rows else "-"

    lines = [
        "## Saathi eval diff",
        "",
        f"| | base | head |",
        "|---|---|---|",
        f"| pass (shared cases) | {rate([base[i] for i in shared])} | {rate([head[i] for i in shared])} |",
        f"| regressions | | {len(regressions)} |",
        f"| fixes | | {len(fixes)} |",
        "",
    ]
    if regressions:
        lines += ["### Regressions", ""] + [f"- `{i}`: {why(head[i])}" for i in regressions] + [""]
    if fixes:
        lines += ["### Fixes", ""] + [f"- `{i}`" for i in fixes] + [""]
    only = sorted(head.keys() - base.keys())
    if only:
        lines += [f"{len(only)} cases ran only on head (new, or errored on base)."]
    return "\n".join(lines) + "\n", len(regressions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--max-regressions", type=int, default=2)
    args = parser.parse_args()
    text, regressions = diff(load(args.base), load(args.head))
    print(text)
    if regressions > args.max_regressions:
        print(f"FAIL: {regressions} regressions > allowed {args.max_regressions}")
        sys.exit(1)


if __name__ == "__main__":
    main()
