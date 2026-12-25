"""Lets the agent do every job many times and saves what it did."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from distill.trace import effects

from .agent import run_agent
from .unseen import JOBS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8081")
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--jobs", nargs="*", default=list(JOBS))
    ap.add_argument("--changed", action="store_true", help="use the policy after the change")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def one(name: str, seed: int) -> tuple[str, dict]:
        job = JOBS[name]
        case = job.task(seed, job.changed if args.changed else None)
        trace, cost = run_agent(case, args.url, seed)
        right = effects(trace.calls, case.tools) == effects(case.truth, case.tools)
        return name, {**trace.to_dict(), "seed": seed, "right": right, "cost": cost}

    done = {(n, json.loads(line)["seed"]) for n in args.jobs if (args.out / f"{n}.jsonl").exists()
            for line in (args.out / f"{n}.jsonl").read_text().splitlines()}  # fmt: skip
    # In blocks of five, because runs of the same job share a long prompt that the server can reuse. Stopping early
    # still leaves every job with about the same number of runs.
    seeds = range(args.first, args.first + args.runs)
    todo = [
        (n, s)
        for block in range(0, args.runs, 5)
        for n in args.jobs
        for s in seeds[block : block + 5]
        if (n, s) not in done
    ]
    with ThreadPoolExecutor(2) as pool:
        for name, row in pool.map(lambda t: one(*t), todo):
            with (args.out / f"{name}.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
