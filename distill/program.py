"""A learned program: which reads it needs, which writes it makes, and how sure it is."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, fields
from typing import Any

from .expr import ON_DEMAND, Const, Expr, Pick, extend
from .helpers import NotCovered
from .hole import Doubt, Hole
from .trace import Call, Toolbox


@dataclass
class Read:
    """Fetches something. `each` is the list whose items it is made for, if it is made once per item."""

    name: str
    tool: str
    args: dict[str, Hole]
    each: Expr | None = None


@dataclass
class Write:
    tool: str
    args: dict[str, Hole]


@dataclass
class Choice:
    """The first branch whose test holds. Without branches, the writes are always made."""

    branches: list[tuple[Hole, list[Write]]]
    otherwise: list[Write] = field(default_factory=list)


@dataclass
class Loop:
    """One call for every item of a list that passes the test."""

    each: Expr
    when: Hole
    write: Write


class Facts:
    """What the program knows, fetched on demand and at most once."""

    def __init__(
        self,
        known: dict[str, Any],
        reads: dict[str, Read],
        call: Any,
        doubts: list[Doubt],
        parent: Any = None,
    ):
        self.known, self.reads, self.call, self.doubts, self.parent = known, reads, call, doubts, parent

    def extend(self, more: dict[str, Any]) -> Facts:
        return Facts(dict(more), self.reads, self.call, self.doubts, self)

    def _top(self) -> Facts:
        return self.parent._top() if self.parent else self

    def __contains__(self, name: str) -> bool:
        return name in self.known or name in self.reads or (self.parent is not None and name in self.parent)

    def __getitem__(self, name: str) -> Any:
        if name in self.known:
            return self.known[name]
        read = self.reads.get(name)
        if read is None or (read.each is None and self.parent is not None):
            if self.parent is None:
                raise NotCovered(f"{name} is not known here")
            return self.parent[name]
        args = {}
        for p, hole in read.args.items():
            args[p], doubt = hole.decide(self)
            if doubt.share > 0:
                self.doubts.append(doubt)
        self.known[name] = self.call(read.tool, args)
        return self.known[name]

    def get(self, name: str) -> Any:
        return self[name]


@dataclass
class Plan:
    writes: list[Call] = field(default_factory=list)
    doubts: list[Doubt] = field(default_factory=list)
    refused: str = ""  # set when there is no plan at all
    reads: int = 0

    @property
    def doubt(self) -> float:
        return 1.0 if self.refused else max((d.share for d in self.doubts), default=0.0)

    def reason(self, limit: float) -> str:
        if self.refused:
            return self.refused
        for d in sorted(self.doubts, key=lambda d: -d.share):
            if d.share > limit:
                return explain(d)
        return ""


def explain(d: Doubt) -> str:
    text = f"{d.text}: `{d.rule}` says {_say(d.says)}"
    if d.rival is None:
        return text + ", but other rules that fit the past runs cannot handle this case."
    return text + f", but `{d.rival}` also fits the past runs and says {_say(d.rival_says)}."


def _say(v: Any) -> str:
    return {True: "yes", False: "no"}.get(v, repr(v)) if isinstance(v, bool) else repr(v)


@dataclass
class Program:
    reads: list[Read]
    steps: list[Choice | Loop]
    tools: Toolbox
    name: str = "job"

    def plan(self, task: dict[str, Any], call: Any = None) -> Plan:
        """Works out every write without making any. Reads are carried out."""
        plan = Plan()
        call = call or self.tools.call

        def counted(tool: str, args: dict[str, Any]) -> Any:
            plan.reads += 1
            return call(tool, args)

        facts = Facts({"task": task}, {r.name: r for r in self.reads}, counted, plan.doubts)
        try:
            for step in self.steps:
                if isinstance(step, Loop):
                    items = step.each.ev(facts)
                    if not isinstance(items, list):
                        raise NotCovered("not a list")
                    for item in items:
                        here = extend(facts, x=item)
                        if self._decide(step.when, here, plan):
                            plan.writes.append(self._fill(step.write, here, plan))
                    continue
                todo = step.otherwise
                for when, writes in step.branches:
                    if self._decide(when, facts, plan):
                        todo = writes
                        break
                plan.writes += [self._fill(w, facts, plan) for w in todo]
        except NotCovered as why:
            plan.refused = str(why)
            plan.writes = []
        return plan

    def _decide(self, hole: Hole, facts: Facts, plan: Plan) -> Any:
        try:
            value, doubt = hole.decide(facts)
        except (TypeError, AttributeError, ValueError, OverflowError) as bad:
            raise NotCovered(f"{hole.label}: unexpected data ({bad})") from None
        if doubt.share > 0:
            doubt.text = hole.label
            plan.doubts.append(doubt)
        return value

    def _fill(self, w: Write, facts: Facts, plan: Plan) -> Call:
        return Call(w.tool, {p: self._decide(h, facts, plan) for p, h in w.args.items()})

    # --- as Python source ---------------------------------------------------------------------------

    def used_reads(self) -> list[Read]:
        """Only the reads that the best rules look at, in an order that works."""
        by_name = {r.name: r for r in self.reads}
        need: list[str] = []

        def visit(e: Expr) -> None:
            for root in sorted(e.roots()):
                if root in by_name and root not in need:
                    for h in by_name[root].args.values():
                        visit(h.best)
                    if by_name[root].each:
                        visit(by_name[root].each)
                    need.append(root)

        for step in self.steps:
            if isinstance(step, Loop):
                visit(step.each)
            for h in _holes(step):
                visit(h.best)
        return [by_name[n] for n in need]

    def source(self) -> str:
        used = self.used_reads()
        singles = [r for r in used if r.each is None]
        # A read is made straight away if it is always needed. The others wait until something asks for them.
        always: set[str] = set()
        for step in self.steps:
            if isinstance(step, Loop):
                always |= step.each.roots()
            elif step.branches:
                always |= _surely(step.branches[0][0].best)
            else:
                for w in step.otherwise:
                    for h in w.args.values():
                        always |= _surely(h.best)
        grew = True
        while grew:
            grew = False
            for r in singles:
                if r.name in always:
                    more = set().union(*(h.best.roots() for h in r.args.values())) - always
                    always |= more
                    grew = grew or bool(more)
        lazy = frozenset(r.name for r in used if r.name not in always or r.each is not None)
        token = ON_DEMAND.set(lazy)
        try:
            body = self._body(used, lazy)
        finally:
            ON_DEMAND.reset(token)
        text = "\n".join(body)
        names = [n for n in HELPERS if f"{n}(" in text]
        head = [f'"""{self.name}: written by Distill from past runs. Edit the runs, not this file."""', ""]
        if "re." in text:
            head += ["import re", ""]
        head += [f"from distill.helpers import {', '.join(names)}", ""] if names else []
        return "\n".join([*head, "", "def run(task, tools):", *body, ""])

    def _body(self, used: list[Read], lazy: frozenset[str]) -> list[str]:
        out: list[str] = []

        def call(r: Read) -> str:
            return f"tools.{r.tool}({', '.join(f'{p}={h.best.py()}' for p, h in r.args.items())})"

        for r in used:
            if r.each is None:
                out.append(f"    {r.name} = {f'once(lambda: {call(r)})' if r.name in lazy else call(r)}")
        for step in self.steps:
            if isinstance(step, Loop):
                out += self._loop_lines(step, used)
                continue
            lines: list[str] = []
            for i, (when, writes) in enumerate(step.branches):
                lines.append(f"    {'elif' if i else 'if'} {when.best.py()}:")
                lines += [line for w in writes for line in self._call(w, "        ")]
            if step.branches and step.otherwise:
                lines.append("    else:")
            pad = "        " if step.branches else "    "
            lines += [line for w in step.otherwise for line in self._call(w, pad)]
            # Choosing an item is long to read, so it gets a name when it is used twice.
            picks = {e.py() for h in _holes(step) for e in _parts(h.best) if isinstance(e, Pick)}
            for text in sorted(picks, key=len, reverse=True):
                if sum(line.count(text) for line in lines) > 1:
                    out.append(f"    best = {text}")
                    lines = [line.replace(text, "best") for line in lines]
                    break
            out += lines
        return out or ["    pass"]

    def _loop_lines(self, step: Loop, used: list[Read]) -> list[str]:
        out = [f"    for x in {step.each.py()}:"]
        roots = set().union(*(h.best.roots() for h in _holes(step)))
        for r in used:
            if r.each is not None and r.name in roots:
                args = ", ".join(f"{p}={h.best.py()}" for p, h in r.args.items())
                out.append(f"        {r.name} = once(lambda x=x: tools.{r.tool}({args}))")
        pad = "        "
        if step.when.best != Const(True):
            out.append(f"        if {step.when.best.py()}:")
            pad = "            "
        return [*out, *self._call(step.write, pad)]

    def _call(self, w: Write, pad: str) -> list[str]:
        args = [f"{p}={h.best.py()}" for p, h in w.args.items()]
        line = f"{pad}tools.{w.tool}({', '.join(args)})"
        if len(line) <= 110:
            return [line]
        return [f"{pad}tools.{w.tool}(", *(f"{pad}    {a}," for a in args), f"{pad})"]

    def open_questions(self, limit: int = 6) -> list[dict[str, Any]]:
        """Where the past runs leave more than one rule standing, most open first."""
        out = []
        holes = itertools.chain.from_iterable(_holes(s) for s in self.steps)
        for h in holes:
            if len(h.options) > 1:
                share = 1 - h.weights[0] / sum(h.weights)
                rivals = [str(e) for _, e in h.options[1:6]]
                out.append(
                    {
                        "about": h.label,
                        "rule": str(h.best),
                        "rivals": rivals,
                        "open": share,
                        "count": len(h.options),
                    }
                )
        return sorted(out, key=lambda q: -q["open"])[:limit]


def _holes(step: Choice | Loop) -> list[Hole]:
    if isinstance(step, Loop):
        return [step.when, *step.write.args.values()]
    out = [w for w, _ in step.branches]
    for writes in [*(b for _, b in step.branches), step.otherwise]:
        out += [h for w in writes for h in w.args.values()]
    return out


def _parts(e: Expr) -> list[Expr]:
    """The expression and everything inside it."""
    out = [e]
    for f in fields(e):  # type: ignore[arg-type]
        v = getattr(e, f.name)
        for inner in v if isinstance(v, tuple) else (v,):
            if isinstance(inner, Expr):
                out += _parts(inner)
    return out


def _surely(e: Expr) -> set[str]:
    """Names an expression looks at whatever happens, given that later parts may be skipped."""
    from .expr import Both
    from .learn import When

    if isinstance(e, Both):
        return _surely(e.a)
    if isinstance(e, When):
        return _surely(e.test)
    return e.roots()


HELPERS = [
    "add_days", "cut", "date_part", "days_between", "get", "lookup", "money", "nth", "number_text", "once",
    "pick", "spot",
]  # fmt: skip

__all__ = ["Choice", "Facts", "Loop", "Plan", "Program", "Read", "Write", "explain"]
