"""How the written code does on new tasks, by number of runs it learned from. Uses the simulated clerk."""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from distill.compiler import CompileError, compile_traces
from distill.trace import Recorder, effects

from .clerk import clerk
from .unseen import JOBS, UNSEEN


def one(spec: tuple[str, int, int, float, int]) -> dict:
    name, runs, seed, slips, asks = spec
    job, rng, traces = JOBS[name], random.Random(f"{seed}-{slips}"), []
    for i in range(runs):
        case = job.task(seed * 100_000 + i)
        rec = Recorder(case.tools, case.task, str(i))
        clerk(case, rec, rng, slips)
        traces.append(rec.trace)
    out = {"job": name, "unseen": name in UNSEEN, "runs": runs, "seed": seed, "slips": slips}
    try:
        done = compile_traces(traces, case.tools, name)
    except CompileError as e:
        return {**out, "failed": str(e)}
    answers = []
    for i in range(asks):
        case = job.task(50_000_000 + i)
        done.program.tools = case.tools
        plan = done.program.plan(case.task)
        right = not plan.refused and effects(plan.writes, case.tools) == effects(case.truth, case.tools)
        answers.append([round(plan.doubt, 4), right])
    return {**out, "odd": len(done.odd), "answers": answers, "source": done.program.source()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, nargs="*", default=[5, 10, 20, 40])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--slips", type=float, nargs="*", default=[0.0, 0.05, 0.15])
    ap.add_argument("--asks", type=int, default=200)
    ap.add_argument("--jobs", nargs="*", default=list(JOBS))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    specs = [
        (n, r, s, q, args.asks)
        for q in args.slips
        for r in args.runs
        for s in range(1, args.seeds + 1)
        for n in args.jobs
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, specs))
    args.out.write_text(json.dumps(rows))
    for r in rows:
        if "failed" not in r:
            sure = [ok for d, ok in r["answers"] if d <= 0.05]
            r["sum"] = (len(sure), len(sure) - sum(sure))
    for q in args.slips:
        for group in (False, True):
            for n in args.runs:
                g = [
                    r
                    for r in rows
                    if r["slips"] == q and r["runs"] == n and r["unseen"] == group and r["job"] != "complaints"
                ]
                asked = args.asks * len(g)
                acted, wrong = (sum(r["sum"][k] for r in g if "sum" in r) for k in (0, 1))
                print(f"slips {q:.0%} {'unseen' if group else 'seen'} runs {n}: no code {sum('failed' in r for r in g)}/{len(g)}, "
                      f"answered {acted / max(asked, 1):.1%}, wrong {wrong / max(acted, 1):.2%}")  # fmt: skip


if __name__ == "__main__":
    main()
