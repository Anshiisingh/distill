"""Turns a job into plain data for the web page."""

from __future__ import annotations

import re
from typing import Any

from distill.compiler import Compiled, recorded
from distill.expr import Both, Cmp, Const, Expr
from distill.helpers import NotCovered
from distill.hole import Hole
from distill.learn import is_num
from distill.program import Choice, Facts

COPY = re.compile(r"^\w+(\['\w+'\])*$")


def _limits(e: Expr) -> list[Cmp]:
    """The comparisons with a fixed number inside a test."""
    if isinstance(e, Both):
        return _limits(e.a) + _limits(e.b)
    return [e] if isinstance(e, Cmp) and isinstance(e.b, Const) and is_num(e.b.value) else []


def _tools(writes: list[Any]) -> str:
    return " and ".join(w.tool for w in writes)


def scales(done: Compiled) -> list[dict[str, Any]]:
    """For each limit in the code: where the past runs fell, and the gap in which the limit could be anywhere."""
    program, out = done.program, []
    runs = [
        Facts({"task": t.task}, {r.name: r for r in program.reads}, recorded(t, program.tools), []) for t in done.used
    ]
    for step in program.steps:
        if not isinstance(step, Choice):
            continue
        left = list(runs)
        for k, (hole, writes) in enumerate(step.branches):
            rows = [(f, _try(hole.best, f)) for f in left]
            rest = step.branches[k + 1 :]
            other = _tools(rest[0][1]) if len(rest) == 1 and not step.otherwise else _tools(step.otherwise)
            for cmp in _limits(hole.best):
                points = [
                    {"value": v, "yes": bool(took)}
                    for f, took in rows
                    if took is not None and is_num(v := _try(cmp.a, f))
                ]
                scale = _scale(hole, cmp, points)
                if scale:
                    out.append({**scale, "yes": _tools(writes), "no": other if not rest or step.otherwise else ""})
            left = [f for f, took in rows if took is False]
    return out


def _scale(hole: Hole, cmp: Cmp, points: list[dict[str, Any]]) -> dict[str, Any] | None:
    up = cmp.op.startswith(">")
    passed = [p["value"] for p in points if _passes(cmp, p["value"])]
    failed = [p["value"] for p in points if not _passes(cmp, p["value"])]
    if not passed or not failed:
        return None
    low, high = (max(failed), min(passed)) if up else (max(passed), min(failed))
    rivals = sorted({c.b.value for _, e in hole.options for c in _limits(e) if c.a == cmp.a})
    return {
        "about": hole.label, "fact": cmp.a.py(), "limit": cmp.b.value, "op": cmp.op, "points": points,
        "low": low, "high": high, "rivals": rivals,
    }  # fmt: skip


def _passes(cmp: Cmp, v: float) -> bool:
    return Cmp(cmp.op, Const(v), cmp.b).ev({})


def _try(e: Expr, facts: Facts) -> Any:
    try:
        return e.ev(facts)
    except (NotCovered, TypeError):
        return None


def code_lines(done: Compiled, limit: float) -> list[dict[str, Any]]:
    """The written code, with the open question that belongs to each line."""
    # A value that is simply copied is not worth a question, even if a longer rule would copy it too.
    questions = [q for q in done.program.open_questions(20) if q["open"] > limit and not COPY.match(q["rule"])]
    out = []
    for text in done.program.source().rstrip().split("\n"):
        hit = next((q for q in questions if q["rule"] in text and _belongs(q["about"], text)), None)
        if hit:
            questions.remove(hit)
        out.append({"text": text, "question": hit})
    return out


def _belongs(about: str, line: str) -> bool:
    if about.startswith("whether"):
        return line.lstrip().startswith(("if ", "elif "))
    param, tool = about.split(" of ")
    return f"tools.{tool}(" in line and f"{param}=" in line or line.lstrip().startswith(f"{param}=")
