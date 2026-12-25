"""What Distill makes of the runs recorded from the real agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from distill.compiler import CompileError, compile_traces
from distill.trace import Trace, effects

from .unseen import JOBS, UNSEEN


def report(name: str, rows: list[dict], asks: int) -> dict:
    out = {
        "job": name, "title": JOBS[name].title, "unseen": name in UNSEEN, "runs": len(rows),
        "agent_right": sum(r["right"] for r in rows),
        "agent_seconds": round(sum(r["cost"]["seconds"] for r in rows) / len(rows), 1),
        "agent_tokens": round(sum(r["cost"]["tokens_in"] + r["cost"]["tokens_out"] for r in rows) / len(rows)),
    }  # fmt: skip
    try:
        done = compile_traces([Trace.from_dict(r) for r in rows], JOBS[name].task(0).tools, name)
    except CompileError as e:
        return {**out, "failed": str(e)}
    tally = {"right": 0, "wrong": 0, "asked": 0, "wrong_if_never_asking": 0}
    for i in range(asks):
        case = JOBS[name].task(50_000_000 + i)
        done.program.tools = case.tools
        plan = done.program.plan(case.task)
        ok = not plan.refused and effects(plan.writes, case.tools) == effects(case.truth, case.tools)
        tally["wrong_if_never_asking"] += not ok and not plan.refused
        tally["asked" if plan.doubt > 0.05 else "right" if ok else "wrong"] += 1
    return {**out, **tally, "asks": asks, "odd": len(done.odd), "source": done.program.source()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--asks", type=int, default=200)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows = []
    for name in JOBS:
        f = args.folder / f"{name}.jsonl"
        if f.exists():
            rows.append(report(name, [json.loads(line) for line in f.read_text().splitlines()][: args.runs], args.asks))
            print({k: v for k, v in rows[-1].items() if k != "source"})
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
