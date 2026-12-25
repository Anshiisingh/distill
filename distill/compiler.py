"""Turns recorded runs of an agent into a program."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .expr import Const, Expr, Field, Path, Pick
from .helpers import NotCovered
from .hole import Hole
from .learn import MISS, Priced, Scope, When, ev, is_date, learn_test, learn_value, same
from .program import Choice, Loop, Program, Read, Write
from .trace import Call, Toolbox, Trace, canon, effects

ODD_RUN = 12.0  # bits: what it costs to call a run a mistake of the agent, instead of finding a rule for it
MAX_ODD = 0.3


class CompileError(Exception):
    """No program explains enough of the runs. The message says which part could not be explained."""


class _Drop(Exception):
    def __init__(self, traces: set[int], why: str):
        self.traces, self.why = traces, why


@dataclass
class Compiled:
    program: Program
    used: list[Trace]
    odd: list[tuple[Trace, str]] = field(default_factory=list)  # runs that do not fit, and what does not fit

    def replay(self) -> dict[str, int]:
        """Runs the program again on the past runs, using the recorded answers of the read tools."""
        out = Counter({"same": 0, "different": 0, "needs a read the agent skipped": 0})
        for t in self.used:
            out[replay(self.program, t)] += 1
        return dict(out)


def recorded(trace: Trace, tools: Toolbox) -> Any:
    """Answers read calls from the recording."""
    known = {_key(c): c.result for c in trace.calls if not tools.is_write(c.tool)}

    def call(tool: str, args: dict[str, Any]) -> Any:
        key = _key(Call(tool, args))
        if key not in known:
            raise NotCovered("this read is not in the recording")
        return known[key]

    return call


def replay(program: Program, trace: Trace) -> str:
    plan = program.plan(trace.task, recorded(trace, program.tools))
    if plan.refused:
        return "needs a read the agent skipped" if "recording" in plan.refused else "different"
    same_effects = effects(plan.writes, program.tools) == effects(trace.calls, program.tools)
    return "same" if same_effects else "different"


def _key(c: Call) -> str:
    return json.dumps([c.tool, canon(c.args)], sort_keys=True, default=str)


def compile_traces(traces: list[Trace], tools: Toolbox, name: str = "job", seed: int = 0) -> Compiled:
    if len(traces) < 2:
        raise CompileError("at least two runs are needed")
    kept = list(range(len(traces)))
    odd: list[tuple[Trace, str]] = []
    allowed = max(1, int(MAX_ODD * len(traces)))
    while True:
        try:
            program = _Compiler([traces[i] for i in kept], tools, name, seed).run()
            return Compiled(program, [traces[i] for i in kept], odd)
        except _Drop as drop:
            if len(odd) + len(drop.traces) > allowed:
                raise CompileError(f"{drop.why}: too many runs do not follow one rule") from None
            odd += [(traces[kept[i]], drop.why) for i in sorted(drop.traces)]
            kept = [k for i, k in enumerate(kept) if i not in drop.traces]


class _Compiler:
    def __init__(self, traces: list[Trace], tools: Toolbox, name: str, seed: int):
        self.traces, self.tools, self.name = traces, tools, name
        self.rng = random.Random(seed)
        self.envs: list[dict[str, Any]] = [{"task": t.task} for t in traces]
        self.reads: list[Read] = []
        self.records: list[dict[str, dict[str, tuple[dict[str, Any], Any]]]] = []
        for t in traces:
            by_tool: dict[str, dict[str, tuple[dict[str, Any], Any]]] = {}
            for c in t.calls:
                if c.tool in tools and not tools.is_write(c.tool):
                    by_tool.setdefault(c.tool, {})[_key(c)] = (c.args, c.result)
            self.records.append(by_tool)

    def run(self) -> Program:
        self._bind_reads()
        spots: dict[str, list[float]] = {}
        for t in self.traces:
            for i, c in enumerate(t.calls):
                if c.tool in self.tools and self.tools.is_write(c.tool) and not c.failed:
                    spots.setdefault(c.tool, []).append(i)
        order = sorted(spots, key=lambda k: sum(spots[k]) / len(spots[k]))
        return Program(self.reads, self._steps(order), self.tools, self.name)

    # --- reads ------------------------------------------------------------------------------------------

    def _bind_reads(self) -> None:
        todo = sorted({t for r in self.records for t in r}, key=lambda t: self._first(t))
        for _ in range(3):
            left = []
            for tool in todo:
                if not self._bind(tool):
                    left.append(tool)
            if len(left) == len(todo):
                break
            todo = left

    def _first(self, tool: str) -> float:
        at = [i for t in self.traces for i, c in enumerate(t.calls) if c.tool == tool]
        return sum(at) / len(at)

    def _bind(self, tool: str) -> bool:
        rows = [i for i, r in enumerate(self.records) if tool in r]
        if len(rows) < 2:
            return True
        calls = {i: list(self.records[i][tool].values()) for i in rows}
        params = sorted({p for i in rows for a, _ in calls[i] for p in a})
        if not params:
            self._add_read(tool, {}, {i: calls[i][0][1] for i in rows})
            return True
        single = [i for i in rows if len(calls[i]) == 1]
        if len(single) >= 0.7 * len(rows):
            holes = {}
            for p in params:
                scope = Scope([self.envs[i] for i in single])
                targets = [calls[i][0][0].get(p) for i in single]
                got = self._fit(scope, targets, single, lambda s, t: learn_value(s, t, branch=False), None)
                if got is None:
                    return False
                holes[p] = Hole(got, f"{p} of {tool}")
            results = {}
            for i in rows:
                args = {p: ev(h.best, self.envs[i]) for p, h in holes.items()}
                hit = [res for a, res in calls[i] if all(same(args[p], a.get(p)) for p in params)]
                if hit:
                    results[i] = hit[0]
            self._add_read(tool, holes, results)
            return True
        # Several different calls in one run: look for plain facts that match one of them every time.
        scope = Scope([self.envs[i] for i in rows])
        columns = scope.texts + scope.nums + scope.dates
        per_param = []
        for p in params:
            fits = [
                (c, e) for c, e, col in columns
                if sum(any(same(v, a.get(p)) for a, _ in calls[i]) for v, i in zip(col, rows, strict=True)) >= 0.9 * len(rows)
            ]  # fmt: skip
            per_param.append(sorted(fits, key=lambda f: f[0])[:6])
        if not all(per_param) or len(params) > 2:
            return False
        seen: set[tuple[Any, ...]] = set()
        combos = (
            [(x,) for x in per_param[0]] if len(params) == 1 else [(x, y) for x in per_param[0] for y in per_param[1]]
        )
        for combo in combos:
            results = {}
            for i in rows:
                args = [ev(e, self.envs[i]) for _, e in combo]
                for a, res in calls[i]:
                    if all(same(v, a.get(p)) for v, p in zip(args, params, strict=True)):
                        results[i] = res
            mark = tuple(json.dumps(results.get(i), sort_keys=True, default=str) for i in rows)
            if len(results) >= 0.9 * len(rows) and mark not in seen:
                seen.add(mark)
                self._add_read(
                    tool,
                    {p: Hole([o], f"{p} of {tool}") for p, o in zip(params, combo, strict=True)},
                    results,
                )
        return bool(seen)

    def _add_read(self, tool: str, args: dict[str, Hole], results: dict[int, Any], each: Expr | None = None) -> str:
        words = tool.split("_")
        base = "_".join(words[1:]) if len(words) > 1 else tool + "_result"
        name, n = base, 2
        while name in {"task", "x", "tools"} | {r.name for r in self.reads}:
            name, n = f"{base}_{n}", n + 1
        self.reads.append(Read(name, tool, args, each))
        for i, res in results.items():
            self.envs[i][name] = res
        return name

    # --- learning with some wrong runs --------------------------------------------------------------------

    def _fit(
        self, scope: Scope, targets: list[Any], rows: list[int], learn: Any, why: str | None
    ) -> list[Priced] | None:
        """Learns from all rows if a cheap rule fits. If not, looks for a few runs that spoil it.

        `rows` says which run each row came from. Odd runs are reported by raising _Drop.
        """
        full = learn(scope, targets)
        price = full[0][0] if full else float("inf")
        if price < 1.25 * ODD_RUN or len(targets) < 6:
            if not full and why:
                raise CompileError(why)
            return full or None
        best: tuple[float, set[int]] | None = None
        runs = sorted(set(rows))
        votes: Counter[frozenset[int]] = Counter()
        for k in range(18):
            size = max(3, int(len(runs) * (0.35, 0.5, 0.7)[k % 3]))
            chosen = set(self.rng.sample(runs, min(size, len(runs))))
            part = [j for j, r in enumerate(rows) if r in chosen]
            rules = learn(Scope([scope.envs[j] for j in part]), [targets[j] for j in part])
            for c, e in rules[:3]:
                bad = {rows[j] for j, t in enumerate(targets) if not same(ev(e, scope.envs[j]), t)}
                if len(bad) <= MAX_ODD * len(runs):
                    total = c + ODD_RUN * len(bad)
                    votes[frozenset(bad)] += 1
                    if best is None or total < best[0]:
                        best = (total, bad)
            if best and votes[frozenset(best[1])] >= 6:
                break  # different samples keep naming the same runs
        # A rare but real case looks like a mistake at first. Take each odd run back if a rule can explain it after all.
        again = bool(best)
        while best and again:
            again = False
            for r in sorted(best[1]):
                part = [j for j, q in enumerate(rows) if q == r or q not in best[1]]
                for c, e in learn(Scope([scope.envs[j] for j in part]), [targets[j] for j in part])[:3]:
                    bad = {rows[j] for j, t in enumerate(targets) if not same(ev(e, scope.envs[j]), t)}
                    if c + ODD_RUN * len(bad) < best[0]:
                        best, again = (c + ODD_RUN * len(bad), bad), True
                if again:
                    break
        if best and best[1] and best[0] < price:
            raise _Drop(best[1], why or "a lookup")
        if not full and why:
            raise CompileError(why)
        return full or None

    # --- writes -----------------------------------------------------------------------------------------

    def _steps(self, order: list[str]) -> list[Choice | Loop]:
        steps: list[Choice | Loop] = []
        groups: dict[tuple[bool, ...], list[Write]] = {}  # writes that are made in exactly the same runs
        picks: list[tuple[float, Expr]] = []
        for tool in order:
            calls = [[c for c in t.calls if c.tool == tool and not c.failed] for t in self.traces]
            used = [i for i, c in enumerate(calls) if c]
            many = {i for i in used if len(calls[i]) > 1}
            if len(many) > 0.2 * len(used):
                steps.append(self._loop(tool, calls))
                continue
            if many:
                # Usually one call, sometimes more: a short list, or an agent that repeated itself?
                try:
                    steps.append(self._loop(tool, calls))
                    continue
                except (_Drop, CompileError):
                    raise _Drop(many, f"{tool} was called more than once") from None
            scope = Scope([self.envs[i] for i in used])
            write = Write(tool, {})
            for p in self._params(tool, calls):
                hole = self._arg(tool, p, scope, [calls[i][0].args.get(p) for i in used], used)
                write.args[p] = hole
                # Whether anything could be chosen often decides what happens, and that choice is already paid for.
                picks += [
                    (2.0 + k, e.a)
                    for k, (_, e) in enumerate(hole.options[:3])
                    if isinstance(e, Field) and isinstance(e.a, Pick)
                ]
            groups.setdefault(tuple(bool(c) for c in calls), []).append(write)
        while groups:
            # Writes that never happen together are alternatives of one decision.
            first = next(iter(groups))
            family, taken = {first: groups.pop(first)}, list(first)
            for labels in list(groups):
                if not any(a and b for a, b in zip(labels, taken, strict=True)):
                    family[labels] = groups.pop(labels)
                    taken = [a or b for a, b in zip(labels, taken, strict=True)]
            steps.append(self._choice(family, picks))
        return steps

    def _choice(self, family: dict[tuple[bool, ...], list[Write]], picks: list[tuple[float, Expr]]) -> Choice:
        """Orders the alternatives so that each test is as simple as possible, like a written policy."""
        rows = list(range(len(self.traces)))
        branches: list[tuple[Hole, list[Write]]] = []
        while family:
            if len(family) == 1:
                labels, writes = next(iter(family.items()))
                if all(labels[i] for i in rows):
                    return Choice(branches, writes)
            scope = Scope([self.envs[i] for i in rows])
            ways = []
            for labels, writes in family.items():
                options = learn_test(scope, [labels[i] for i in rows], picks)
                # Later tests get simpler when more runs are out of the way.
                left = sum(1 for i in rows if labels[i])
                ways.append((options[0][0] if options else 99.0, -left, labels, writes))
            _, _, labels, writes = min(ways, key=lambda w: (w[0], w[1]))
            names = " and ".join(w.tool for w in writes)
            options = self._fit(scope, [labels[i] for i in rows], rows,
                                lambda s, t: learn_test(s, t, picks), f"when to call {names}")  # fmt: skip
            branches.append((Hole(options, f"whether to call {names}"), writes))
            del family[labels]
            rows = [i for i in rows if not labels[i]]
            if not rows:
                break
        return Choice(branches)

    def _params(self, tool: str, calls: list[list[Call]]) -> list[str]:
        order = list(self.tools[tool].params) or []
        seen = [p for cs in calls for c in cs for p in c.args]
        return [p for p in dict.fromkeys(order + seen) if p in seen]

    def _arg(self, tool: str, p: str, scope: Scope, targets: list[Any], rows: list[int]) -> Hole:
        label = f"{p} of {tool}"
        if p in self.tools[tool].free_text:
            return Hole([(0.0, Const(Counter(map(str, targets)).most_common(1)[0][0]))], label)
        if any(t is None for t in targets):
            gone = {r for r, t in zip(rows, targets, strict=True) if t is None}
            if len(gone) <= 0.2 * len(set(rows)):
                raise _Drop(gone, f"{label} was left out")
        return Hole(self._fit(scope, targets, rows, learn_value, label), label)

    def _loop(self, tool: str, calls: list[list[Call]]) -> Loop:
        """One call per item: find the list, the items that were taken, and why."""
        params = [p for p in self._params(tool, calls) if p not in self.tools[tool].free_text]
        scope = Scope(self.envs)
        problem: Exception | None = None
        ways = []
        for cost, lst, col in scope.lists:
            sample = [v for v in col if v is not MISS]
            if not sample or not all(isinstance(i, dict) for v in sample for i in v):
                continue
            fields = list(dict.fromkeys(k for v in sample for i in v for k in i))
            for p in params:
                for f in fields:
                    ok = 0
                    for v, cs in zip(col, calls, strict=True):
                        if v is MISS:
                            ok += not cs
                            continue
                        values = [i.get(f) for i in v]
                        wanted = [c.args.get(p) for c in cs]
                        ok += len(set(map(repr, values))) == len(values) and all(
                            any(same(w, x) for x in values) for w in wanted
                        )
                    if ok >= (1 - MAX_ODD) * len(col):
                        ways.append((-ok, cost, lst, col, p, f))
        ways.sort(key=lambda w: (w[0], w[1]))
        for _, _, lst, col, p, f in ways[:3]:
            try:
                return self._each(tool, calls, lst, col, p, f)
            except CompileError as e:
                problem = problem or e
        raise problem or CompileError(f"{tool} is called several times, but not once per item of a list the agent saw")

    def _each(self, tool: str, calls: list[list[Call]], lst: Expr, col: list[Any], key: str, f: str) -> Loop:
        envs, labels, rows, taken = [], [], [], []
        odd = set()
        for i, (items, cs) in enumerate(zip(col, calls, strict=True)):
            items = [] if items is MISS else items
            matched = set()
            for item in items:
                hit = [c for c in cs if same(c.args.get(key), item.get(f))]
                if len(hit) > 1:
                    odd.add(i)
                matched |= {id(c) for c in hit}
                envs.append({**self.envs[i], "x": item})
                labels.append(bool(hit))
                rows.append(i)
                taken.append(hit[0] if hit else None)
            if len(matched) < len(cs):
                odd.add(i)
        if odd:
            raise _Drop(odd, f"{tool} was called for something that is not on the list, or twice")
        self._bind_item_reads(lst, envs, rows)
        yes = [j for j, c in enumerate(taken) if c]
        inner = Scope([envs[j] for j in yes])
        args = {}
        for p in self._params(tool, calls):
            targets = [taken[j].args.get(p) for j in yes]
            args[p] = self._arg(tool, p, inner, targets, [rows[j] for j in yes])
        options = self._fit(Scope(envs), labels, rows, learn_test, f"which items get {tool}")
        return Loop(lst, Hole(options, f"whether to call {tool} for an item"), Write(tool, args))

    def _bind_item_reads(self, lst: Expr, envs: list[dict[str, Any]], rows: list[int]) -> None:
        """Reads that the agent made once per item, such as the stock of each product on an order."""
        for r in self.reads:
            if r.each == lst:
                for e, i in zip(envs, rows, strict=True):
                    self._item_value(r, e, i)
        bound = {r.tool for r in self.reads}
        for tool in sorted({t for r in self.records for t in r} - bound):
            params = sorted({p for r in self.records for a, _ in r.get(tool, {}).values() for p in a})
            args = {}
            for p in params:
                scope = Scope(envs)
                for cost, e, col in sorted(scope.texts + scope.nums, key=lambda c: c[0]):
                    if not isinstance(e, Path):
                        continue
                    hits = sum(
                        any(same(v, a.get(p)) for a, _ in self.records[i].get(tool, {}).values())
                        for v, i in zip(col, rows, strict=True)
                    )
                    if hits >= 0.6 * sum(1 for i in rows if tool in self.records[i]) > 0:
                        args[p] = Hole([(cost, e)], f"{p} of {tool}")
                        break
            if params and len(args) == len(params) and any("x" in h.best.roots() for h in args.values()):
                name = self._add_read(tool, args, {}, lst)
                for e, i in zip(envs, rows, strict=True):
                    self._item_value(next(r for r in self.reads if r.name == name), e, i)

    def _item_value(self, r: Read, env: dict[str, Any], i: int) -> None:
        want = {p: ev(h.best, env) for p, h in r.args.items()}
        for a, res in self.records[i].get(r.tool, {}).values():
            if all(same(want[p], a.get(p)) for p in want):
                env[r.name] = res


__all__ = ["CompileError", "Compiled", "When", "compile_traces", "is_date", "recorded", "replay"]
