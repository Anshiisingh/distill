"""Follows each job through its whole life with a simulated clerk, and changes the policy half way.

The clerk slips in 5% of runs. When code and clerk differ, a person who knows the policy says who was right.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from distill.job import Job, Settings
from distill.trace import effects

from .clerk import clerk
from .unseen import JOBS


def live(spec: tuple[str, int, int, int, float]) -> dict:
    name, seed, before, after, slips = spec
    job, rng = JOBS[name], random.Random(seed)
    now = {}

    def agent(task, rec):
        clerk(now["case"], rec, rng, slips)

    def judge(task, code, person):
        c = now["case"]
        want = effects(c.truth, c.tools)
        return "code" if effects(code, c.tools) == want else "agent" if effects(person, c.tools) == want else "neither"

    runner = Job(name, lambda _: now["case"].tools, agent, judge, Settings(), seed)
    rows = []
    for i in range(before + after):
        now["case"] = case = job.task(seed * 100_000 + i, job.changed if i >= before else None)
        mode = runner.mode
        out = runner.run(case.task)
        rows.append({
            "i": i, "mode": mode, "by": out.by,
            "right": effects(out.calls, case.tools) == effects(case.truth, case.tools),
            "events": [[e.kind, e.text] for e in out.events],
        })  # fmt: skip
    return {"job": name, "seed": seed, "change_at": before, "slips": slips, "rows": rows, "versions": runner.versions}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="*", default=[n for n in JOBS if n != "complaints"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--before", type=int, default=300)
    ap.add_argument("--after", type=int, default=300)
    ap.add_argument("--slips", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    specs = [(n, s, args.before, args.after, args.slips) for s in range(1, args.seeds + 1) for n in args.jobs]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(live, specs):
            results.append(r)
            print(json.dumps({"job": r["job"], "seed": r["seed"], **describe(r)}), flush=True)
    args.out.write_text(json.dumps(results))


def describe(r: dict) -> dict:
    rows, at = r["rows"], r["change_at"]
    kinds = [(row["i"], k) for row in rows for k, _ in row["events"]]
    code = [row for row in rows if row["by"] == "code"]
    first_live = next((i for i, k in kinds if k == "promoted"), None)
    steady = [row for row in rows[:at] if first_live is not None and row["i"] > first_live]
    alarm = next((i for i, k in kinds if k == "alarm" and i >= at), None)
    return {
        "live_from": first_live,
        "by_code_when_live": round(sum(x["by"] == "code" for x in steady) / len(steady), 3) if steady else None,
        "wrong_by_code_before_change": sum(not x["right"] for x in code if x["i"] < at),
        "wrong_by_code_after_change": sum(not x["right"] for x in code if x["i"] >= at),
        "false_alarms": sum(1 for i, k in kinds if k == "alarm" and i < at),
        "alarm_after": alarm - at if alarm is not None else None,
        "live_again": next((i - at for i, k in kinds if k == "promoted" and alarm is not None and i > alarm), None),
        "versions": len(r["versions"]),
    }


if __name__ == "__main__":
    main()
