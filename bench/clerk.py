"""A simulated clerk: does every job perfectly, except that it slips at a chosen rate.

It stands in for the agent where hundreds of runs are needed, which would take days with a language model here.
Results that use it say so.
"""

from __future__ import annotations

import random
from typing import Any

from distill.trace import Call, Recorder, Toolbox

from .jobs import Case


def look_up(case: Case, rec: Recorder) -> None:
    for t in case.tools.tools.values():
        if not t.writes:
            known = {**case.task, **case.task.get("invoice", {})}
            args = {p: known.get(p) or next(iter(case.world.get("parcels", {None: None}))) for p in t.params}
            rec.call(t.name, args)


def slip(rng: random.Random, calls: list[Call], tools: Toolbox) -> list[Call]:
    """One mistake: a wrong number, a forgotten action, the wrong action or a repeated one."""
    calls = [Call(c.tool, dict(c.args)) for c in calls]
    if not calls:
        return calls
    c, kind = rng.choice(calls), rng.random()
    numbers = [k for k, v in c.args.items() if isinstance(v, int | float)]
    others = [t for t in tools.tools.values() if t.writes and t.name != c.tool]
    if numbers and kind < 0.6:
        c.args[rng.choice(numbers)] += rng.choice([-10, 10, 100, -1, 1])
    elif len(calls) > 1 and kind < 0.8:
        calls.remove(c)
    elif others:
        t = rng.choice(others)
        some = next(iter(c.args.values()))
        c.args = {p: c.args.get(p, some if spec["type"] == "string" else 1) for p, spec in t.params.items()}
        c.tool = t.name
    else:
        calls.append(Call(c.tool, dict(c.args)))
    return calls


def clerk(case: Case, rec: Recorder, rng: random.Random, slips: float) -> bool:
    """Does the task. Returns whether it slipped."""
    look_up(case, rec)
    slipped = rng.random() < slips
    todo: list[Any] = slip(rng, case.truth, case.tools) if slipped else case.truth
    for c in todo:
        rec.call(c.tool, c.args)
    return slipped
