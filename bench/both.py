"""Two writers, one check: act only when the best guess of Distill and the code of the model want the same thing.

Uses the code that is already saved in results/, so it needs no model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from distill.compiler import CompileError, compile_traces
from distill.trace import Call, Trace, effects

from .ask_model import Proxy
from .unseen import JOBS

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    out = []
    for r in json.loads((RESULTS / "model_code.json").read_text()):
        rows = [json.loads(x) for x in (RESULTS / "agent_runs" / f"{r['job']}.jsonl").read_text().splitlines()][
            : r["runs"]
        ]
        tally = {"right": 0, "wrong": 0, "asked": 0}
        try:
            done = compile_traces([Trace.from_dict(x) for x in rows], JOBS[r["job"]].task(0).tools, r["job"])
        except CompileError:
            done = None
        space: dict[str, Any] = {}
        if r["best"]:
            # Written by a model and kept in results/. Read it before you run this on a changed file.
            exec(r["best"]["code"], space)
        for i in range(200):
            case = JOBS[r["job"]].task(50_000_000 + i)
            if done is None or not space:
                tally["asked"] += 1
                continue
            done.program.tools = case.tools
            plan = done.program.plan(case.task)
            calls: list[Call] = []

            def call(tool: str, args: dict, case: Any = case, calls: list = calls) -> Any:
                calls.append(Call(tool, args, {}))
                return {"ok": True} if case.tools.is_write(tool) else case.tools.call(tool, args)

            try:
                space["run"](case.task, Proxy(call))
                agree = not plan.refused and effects(calls, case.tools) == effects(plan.writes, case.tools)
            except Exception:
                agree = False
            right = agree and effects(calls, case.tools) == effects(case.truth, case.tools)
            tally["right" if right else "wrong" if agree else "asked"] += 1
        out.append({"job": r["job"], **tally})
        print(out[-1])
    (RESULTS / "both.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
