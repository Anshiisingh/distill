"""Finds the rules behind single values and yes/no decisions.

Everything here returns priced candidates: (bits, expression). A rule that fits every past run is worth
nothing by itself, because many do. The price says how surprising the rule would be before seeing any run.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from .expr import (
    Agg,
    Both,
    Cmp,
    Const,
    Env,
    Exists,
    Expr,
    Field,
    Has,
    Known,
    Money,
    Op,
    Path,
    Pick,
    Table,
    Truth,
)
from .helpers import NotCovered
from .hole import Hole
from .text import learn_text
from .trace import canon

MISS = object()  # the value could not be worked out for this run
Priced = tuple[float, Expr]
OPTIONS = 200


def is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def is_date(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 10 and v[4] == v[7] == "-" and v[:4].isdigit()


def ev(e: Expr, env: Env) -> Any:
    try:
        return e.ev(env)
    except (NotCovered, TypeError, AttributeError, ValueError, OverflowError):
        return MISS


def column(e: Expr, envs: list[Env]) -> list[Any]:
    return [ev(e, env) for env in envs]


def same(a: Any, b: Any) -> bool:
    return a is not MISS and b is not MISS and canon(a) == canon(b)


@lru_cache(maxsize=100_000)
def number_cost(c: float) -> float:
    """Round numbers are cheap: 5000 is a likelier limit than 4937."""
    if c == 0:
        return 1.0
    text = f"{abs(c):.6f}".rstrip("0").rstrip(".")
    digits = text.replace(".", "").strip("0") or "0"
    decimals = len(text.split(".")[1]) if "." in text else 0
    cost = 2.0 + 3.3 * (len(digits) - 1) + (0 if digits in {"1", "2", "5", "3"} else 1.0) + 0.5 * decimals
    return cost if not (len(digits) == 2 and digits[1] == "5") else cost - 1.5


# --- what is there to look at --------------------------------------------------------------------------


@dataclass
class Scope:
    """All simple facts of a set of runs, each as a column with one value per run."""

    envs: list[Env]
    nums: list[tuple[float, Expr, list[Any]]] = field(default_factory=list)
    texts: list[tuple[float, Expr, list[Any]]] = field(default_factory=list)
    dates: list[tuple[float, Expr, list[Any]]] = field(default_factory=list)
    flags: list[tuple[float, Expr, list[Any]]] = field(default_factory=list)
    lists: list[tuple[float, Expr, list[Any]]] = field(default_factory=list)
    gaps: list[Path] = field(default_factory=list)  # fields that are sometimes empty

    def __post_init__(self):
        paths: dict[Path, None] = {}
        for env in self.envs:
            for root, value in env.items():
                _walk(value, Path(root), paths)
        for p in paths:
            col = column(p, self.envs)
            known = [v for v in col if v is not MISS]
            if not known:
                continue
            if any(v is MISS and _parent_known(p, env) for v, env in zip(col, self.envs, strict=True)):
                self.gaps.append(p)
            cost = 2.0 + 0.5 * len(p.keys) + (0.5 if p.root != "x" else 0)
            if all(isinstance(v, bool) for v in known):
                self.flags.append((cost, p, col))
            elif all(is_num(v) for v in known):
                self.nums.append((cost, p, col))
            elif all(is_date(v) for v in known):
                self.dates.append((cost, p, col))
            elif all(isinstance(v, str) for v in known):
                self.texts.append((cost, p, col))
            elif all(isinstance(v, list) for v in known):
                self.lists.append((cost, p, col))
        for cost, p, _ in list(self.lists):
            self._add_num(cost + 2, Agg("count", p))
            fields, labels = _item_fields(column(p, self.envs))
            if fields is None:
                self._add_num(cost + 2, Agg("sum", p))
                continue
            for f in fields:
                self._add_num(cost + 3, Agg("sum", p, f))
            for key, values in labels.items():
                for v in values:
                    self._add_num(cost + 6, Agg("count", p, None, key, v))
                    for f in fields:
                        self._add_num(cost + 7, Agg("sum", p, f, key, v))
        for (ca, a, _), (cb, b, _) in itertools.permutations(self.dates, 2):
            gaps = [v for v in column(Op("days", a, b), self.envs) if v is not MISS]
            if gaps and sum(v >= 0 for v in gaps) >= len(gaps) / 2:  # count from the earlier day to the later one
                self._add_num(ca + cb + 1, Op("days", a, b))

    def _add_num(self, cost: float, e: Expr) -> None:
        col = column(e, self.envs)
        if any(is_num(v) for v in col) and all(v is MISS or is_num(v) for v in col):
            self.nums.append((cost, e, col))

    def pairs(self) -> list[tuple[float, Expr, list[Any]]]:
        """Numbers made from two numbers, for limits such as "the invoice is at most 2% off"."""
        if not hasattr(self, "_pairs"):
            out = []
            base = sorted(self.nums, key=lambda n: n[0])[:28]
            for (ca, a, xa), (cb, b, xb) in itertools.permutations(base, 2):
                for op in ("-", "*", "+", "/", "rel", "gap"):
                    if op in "*+" and str(a) > str(b) or op == "gap" and str(a) > str(b):
                        continue
                    col = [_calc(op, x, y) for x, y in zip(xa, xb, strict=True)]
                    if any(v is not MISS for v in col):
                        out.append((ca + cb + {"-": 1, "*": 1.5, "rel": 3, "gap": 2.5}.get(op, 2), Op(op, a, b), col))
            self._pairs = out
        return self._pairs

    def matrix(self, pairs: bool) -> np.ndarray:
        """The numbers as rows of a table, with nan where a run has none."""
        name = "_wide" if pairs else "_narrow"
        if not hasattr(self, name):
            facts = self.nums + (self.pairs() if pairs else [])
            setattr(
                self, name, np.array([[np.nan if v is MISS else v for v in col] for _, _, col in facts], dtype=float)
            )
        return getattr(self, name)


def _calc(op: str, x: Any, y: Any) -> Any:
    if x is MISS or y is MISS:
        return MISS
    if op == "-":
        return x - y
    if op == "+":
        return x + y
    if op == "*":
        return x * y
    if op == "gap":
        return abs(x - y)
    if y == 0:
        return MISS
    return abs(x - y) / y if op == "rel" else x / y


def _walk(value: Any, path: Path, out: dict[Path, None]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _walk(v, Path(path.root, (*path.keys, k)), out)
    elif value is not None:
        out.setdefault(path)


def _parent_known(p: Path, env: Env) -> bool:
    return bool(p.keys) and isinstance(ev(Path(p.root, p.keys[:-1]), env), dict)


def _item_fields(col: list[Any]) -> tuple[list[str] | None, dict[str, list[Any]]]:
    items = [i for v in col if isinstance(v, list) for i in v]
    if not items or not all(isinstance(i, dict) for i in items):
        return (None if items and all(is_num(i) for i in items) else []), {}
    fields = [k for k in items[0] if all(is_num(i.get(k)) for i in items)]
    labels = {}
    for k in items[0]:
        values = [i.get(k) for i in items]
        if all(isinstance(v, str | bool) for v in values):
            kinds = sorted(set(values), key=str)
            if len(kinds) <= 6 and len(kinds) < len(values):
                labels[k] = kinds
    return fields, labels


# --- yes/no decisions ----------------------------------------------------------------------------------


@lru_cache(maxsize=50_000)
def _constants(lo: float, hi: float) -> list[float]:
    """Likely limits between two seen values, roundest first."""
    if hi <= lo:
        return []
    out: dict[float, None] = {}
    if lo <= 0 <= hi:
        out[0.0] = None
    top = math.floor(math.log10(max(abs(lo), abs(hi), 1e-3)))
    for power in range(top, top - 5, -1):
        for unit in (5, 1):
            step = unit * 10.0**power
            first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
            if last - first > 40:
                continue
            for k in range(first, last + 1):
                out.setdefault(round(k * step, 6))
        if len(out) >= 24:
            break
    return sorted(out, key=lambda c: (number_cost(c), c))[:24]


@dataclass
class Atom:
    """A family of simple tests on one fact, with the runs it is known to get right."""

    options: list[Priced]
    col: list[Any]  # True, False or MISS for each run, by the cheapest option

    @property
    def cost(self) -> float:
        return self.options[0][0]


def _limits(cost: float, e: Expr, col: list[Any], yes: list[int], no: list[int], up: bool) -> Atom | None:
    """The test "at most c" (up=False) or "at least c" (up=True) that lets all of `yes` pass."""
    ys = [col[i] for i in yes]
    if not up:
        edge = max(ys)
        out = [v for i in no if (v := col[i]) is not MISS and v > edge]
        if not out:
            return None
        lo, hi, ops = edge, min(out), ("<=", "<")
    else:
        edge = min(ys)
        out = [v for i in no if (v := col[i]) is not MISS and v < edge]
        if not out:
            return None
        lo, hi, ops = max(out), edge, (">=", ">")
    options: list[Priced] = []
    for c in _constants(lo, hi):
        if options and cost + number_cost(c) + 1 > options[0][0] + 12:
            break  # the constants come cheapest first
        for j, op in enumerate(ops):
            fits_edge = {"<=": edge <= c, "<": edge < c, ">=": edge >= c, ">": edge > c}[op]
            out_edge = hi if not up else lo
            passes_out = {"<=": out_edge <= c, "<": out_edge < c, ">=": out_edge >= c, ">": out_edge > c}[op]
            if fits_edge and not passes_out:
                shown = int(c) if float(c).is_integer() else c
                options.append((cost + number_cost(c) + 1 + 0.5 * j, Cmp(op, e, Const(shown))))
    if not options:  # no round number fits, so use the edge itself
        options.append((cost + 14, Cmp(ops[0], e, Const(edge))))
    options.sort(key=lambda o: o[0])
    best = options[0][1]
    return Atom(options, [MISS if v is MISS else _holds(best, v) for v in col])


def _holds(cmp: Expr, v: float) -> bool:
    c = cmp.b.value
    return {"<=": v <= c, "<": v < c, ">=": v >= c, ">": v > c}[cmp.op]


def _atoms(scope: Scope, labels: list[bool], extra: list[tuple[float, Expr]], pairs: bool) -> list[Atom]:
    """Simple tests that every yes-run passes and at least one no-run fails."""
    yes = [i for i, x in enumerate(labels) if x]
    no = [i for i, x in enumerate(labels) if not x]
    out: list[Atom] = []

    def offer(options: list[Priced], col: list[Any]) -> None:
        if all(col[i] is True for i in yes) and any(col[i] is False for i in no):
            out.append(Atom(options, col))

    for cost, e, col in scope.flags:
        for neg in (False, True):
            offer([(cost + 0.5 * neg, Truth(e, neg))], [MISS if v is MISS else v != neg for v in col])
    for cost, e in extra:
        for neg in (False, True):
            t = Exists(e, neg)
            offer([(cost + 0.5 * neg, t)], column(t, scope.envs))
    for p in scope.gaps:
        for neg in (False, True):
            t = Has(p, neg)
            offer([(4.0 + 0.5 * len(p.keys), t)], column(t, scope.envs))
    for cost, e, col in scope.texts:
        seen = Counter(v for v in col if v is not MISS)
        if len(seen) > 12 or len(seen) == sum(seen.values()) and len(seen) > 3:
            continue
        for v in seen:
            for neg in (False, True):
                t = Known(e, v, tuple(sorted(seen)), neg)
                offer([(cost + 3 + 0.5 * neg, t)], [MISS if x is MISS else (x == v) != neg for x in col])
    for (ca, a, xa), (cb, b, xb) in itertools.combinations(scope.texts + scope.dates, 2):
        for op in ("==", "!="):
            col = [MISS if x is MISS or y is MISS else (x == y) == (op == "==") for x, y in zip(xa, xb, strict=True)]
            offer([(ca + cb + 1, Cmp(op, a, b))], col)
    facts = scope.nums + (scope.pairs() if pairs else [])
    if facts and yes and no:
        m = scope.matrix(pairs)
        a, b = m[:, yes], m[:, no]
        known = ~np.isnan(a).any(axis=1)
        with np.errstate(invalid="ignore"):
            for up in (False, True):
                beyond = b < a.min(axis=1)[:, None] if up else b > a.max(axis=1)[:, None]
                splits = known & beyond.any(axis=1)
                whole = splits & beyond.all(axis=1)
                # Building every test in full is slow, and only the cheapest can matter.
                for pool in (whole, splits & ~whole):
                    for i in sorted(np.flatnonzero(pool), key=lambda i: facts[i][0])[:80]:
                        atom = _limits(*facts[i], yes, no, up)
                        if atom:
                            out.append(atom)
    out.sort(key=lambda a: a.cost)
    return out


def _full(atom: Atom, no: list[int]) -> bool:
    return all(atom.col[i] is False for i in no)


def learn_test(scope: Scope, labels: list[bool], extra: list[tuple[float, Expr]] = (), depth: int = 1) -> list[Priced]:
    """Tests that are true exactly for the runs labelled True."""
    if all(labels):
        return [(0.0, Const(True))]
    if not any(labels):
        return [(0.0, Const(False))]
    found: list[Priced] = []
    flipped = [not x for x in labels]
    for pairs in (False, True):
        for side, op in ((labels, "and"), (flipped, "or")):
            no = [i for i, x in enumerate(side) if not x]
            atoms = _atoms(scope, side, list(extra), pairs)
            for a in atoms:
                if _full(a, no):
                    found += a.options if op == "and" else [(c, _not(e)) for c, e in a.options]
        if found:
            break
    # Two tests together: each passes all yes-runs, and between them they fail all no-runs.
    limit = min((c for c, _ in found), default=math.inf)
    for side, op in ((labels, "and"), (flipped, "or")):
        no = [i for i, x in enumerate(side) if not x]
        atoms = [a for a in _atoms(scope, side, list(extra), not found) if not _full(a, no)][:200]
        misses = [frozenset(i for i in no if a.col[i] is not False) for a in atoms]
        best: list[tuple[float, Atom, Atom]] = []
        for i, j in itertools.combinations(range(len(atoms)), 2):
            cost = atoms[i].cost + atoms[j].cost + 2
            if cost < limit + 8 and not misses[i] & misses[j]:
                best.append((cost, atoms[i], atoms[j]))
        best.sort(key=lambda b: b[0])
        for _, a, b in best[:12]:
            # A test that is unknown for some runs may only be asked second.
            if any(v is MISS for v in a.col):
                a, b = b, a
            if any(v is MISS for v in a.col):
                continue
            wrap = (lambda e: e) if op == "and" else _not
            for ca, ea in a.options[:8]:
                found.append((ca + b.cost + 2, Both(op, wrap(ea), wrap(b.options[0][1]))))
            for cb, eb in b.options[1:8]:
                found.append((a.cost + cb + 2, Both(op, wrap(a.options[0][1]), wrap(eb))))
    if not found and depth > 0:
        found = _tree(scope, labels, list(extra), depth)
    return _trim(found, scope.envs, labels)


def _tree(scope: Scope, labels: list[bool], extra: list[tuple[float, Expr]], depth: int) -> list[Priced]:
    """Settle some runs with one simple test, then look for a rule for the rest."""
    best: list[Priced] = []
    for side, op in ((labels, "and"), ([not x for x in labels], "or")):
        ranked = []
        for a in _atoms(scope, side, extra, False):
            if any(v is MISS for v in a.col):
                continue
            settled = sum(1 for i, x in enumerate(side) if not x and a.col[i] is False)
            ranked.append((a.cost - 2.0 * settled, a))
        for _, a in sorted(ranked, key=lambda r: r[0])[:3]:
            rest = [i for i, v in enumerate(a.col) if v is not False]
            sub = learn_test(Scope([scope.envs[i] for i in rest]), [labels[i] for i in rest], extra, depth - 1)
            wrap = (lambda e: e) if op == "and" else _not
            for c, e in sub[:20]:
                best.append((a.cost + c + 2, Both(op, wrap(a.options[0][1]), e)))
            for c, e in a.options[1:8]:
                if sub:
                    best.append((c + sub[0][0] + 2, Both(op, wrap(e), sub[0][1])))
    return best


NOT = {"<=": ">", "<": ">=", ">=": "<", ">": "<=", "==": "!=", "!=": "=="}


def _not(e: Expr) -> Expr:
    if isinstance(e, Cmp):
        return Cmp(NOT[e.op], e.a, e.b)
    if isinstance(e, Known):
        return Known(e.a, e.value, e.seen, not e.negate)
    if isinstance(e, Truth | Exists | Has):
        return type(e)(e.a, not e.negate)
    if isinstance(e, Both):
        return Both("or" if e.op == "and" else "and", _not(e.a), _not(e.b))
    if isinstance(e, Const):
        return Const(not e.value)
    raise TypeError(e)


def _trim(options: list[Priced], envs: list[Env], wanted: list[Any]) -> list[Priced]:
    """Keeps the cheapest options that really give the wanted values, once each."""
    out: dict[Expr, float] = {}
    if not options:
        return []
    options.sort(key=lambda o: o[0])
    for cost, e in options:
        if len(out) >= OPTIONS or cost > options[0][0] + 14 and out:
            break
        if e not in out and all(same(ev(e, env), w) for env, w in zip(envs, wanted, strict=True)):
            out[e] = cost
    return [(c, e) for e, c in out.items()]


# --- values -------------------------------------------------------------------------------------------


def learn_value(scope: Scope, targets: list[Any], branch: bool = True) -> list[Priced]:
    """Rules that give every target value."""
    found = _trim(_plain(scope, targets), scope.envs, targets)
    if not found and branch:
        found = _trim(_branch(scope, targets), scope.envs, targets)
    return found


def _match(col: list[Any], targets: list[Any]) -> bool:
    return all(same(v, t) for v, t in zip(col, targets, strict=True))


def _plain(scope: Scope, targets: list[Any]) -> list[Priced]:
    out: list[Priced] = []
    first = targets[0]
    if all(same(t, first) for t in targets):
        out.append((4.0 if not is_num(first) else 2 + number_cost(first), Const(first)))
    if all(is_num(t) for t in targets):
        out += _number(scope, targets)
    elif all(isinstance(t, str) for t in targets):
        for cost, e, col in scope.texts + scope.dates:
            if _match(col, targets):
                out.append((cost, e))
        if all(is_date(t) for t in targets):
            out += _date(scope, targets)
        elif len(set(targets)) > 1 or len(targets) == 1:
            sources = {e: col for _, e, col in scope.texts + scope.dates if all(isinstance(v, str) for v in col)}
            texts = learn_text(targets, sources)
            out += [(c + 3, e) for c, e in texts]
    elif all(isinstance(t, bool) for t in targets):
        for cost, e, col in scope.flags:
            if _match(col, targets):
                out.append((cost, e))
        out += [(c + 1, e) for c, e in learn_test(scope, targets) if not isinstance(e, Const)]
    elif all(isinstance(t, list) for t in targets):
        for cost, e, col in scope.lists:
            if _match(col, targets):
                out.append((cost, e))
    if not all(isinstance(t, list | dict) for t in targets):
        out += _table(scope, targets) + _choose(scope, targets)
    return out


def _date(scope: Scope, targets: list[str]) -> list[Priced]:
    out = []
    for cost, e, col in scope.dates:
        shifts = {
            ev(Op("days", Const(v), Const(t)), {}) if v is not MISS else MISS for v, t in zip(col, targets, strict=True)
        }
        if len(shifts) == 1 and (n := shifts.pop()) is not MISS and n != 0:
            out.append((cost + 1 + number_cost(n), Op("add_days", e, Const(n))))
        for cn, n, ncol in scope.nums:
            if all(is_num(k) and k == int(k) and same(ev(Op("add_days", Const(v), Const(k)), {}), t)
                   for v, k, t in zip(col, ncol, targets, strict=True) if v is not MISS) and MISS not in col:  # fmt: skip
                out.append((cost + cn + 1, Op("add_days", e, n)))
    return out


def _solve(col: list[Any], targets: list[float]) -> list[tuple[str, float]]:
    """A constant c with col * c = target or col + c = target, allowing for cents."""
    if any(v is MISS for v in col):
        return []
    out = []
    plus = targets[0] - col[0]
    if abs(plus) > 1e-9 and all(abs(v + plus - t) <= 0.011 for v, t in zip(col, targets, strict=True)):
        out.append(("+", round(plus, 2)))
    big = max(range(len(col)), key=lambda i: abs(col[i]))
    if col[big]:
        raw = targets[big] / col[big]
        slack = 0.0051 / abs(col[big])
        for d in range(0, 5):
            c = round(raw, d)
            if abs(c - raw) <= slack and c not in (0, 1):
                if all(abs(v * c - t) <= 0.0051 for v, t in zip(col, targets, strict=True)):
                    out.append(("*", c))
                break
    return out


def _number(scope: Scope, targets: list[float]) -> list[Priced]:
    out: list[Priced] = []

    def offer(cost: float, e: Expr, col: list[Any]) -> bool:
        if any(v is MISS for v in col):
            return False
        if all(abs(v - t) <= 1e-6 for v, t in zip(col, targets, strict=True)):
            out.append((cost, e))
            return True
        if all(abs(v - t) <= 0.0051 for v, t in zip(col, targets, strict=True)):
            out.append((cost + 1, Money(e)))
            return True
        return False

    def with_constant(cost: float, e: Expr, col: list[Any]) -> None:
        for op, c in _solve(col, targets):
            shown = int(c) if float(c).is_integer() else c
            if op == "+" and c < 0:
                rule: Expr = Op("-", e, Const(-shown))
            else:
                rule = Op(op, e, Const(shown))
            exact = all(abs(ev(rule, env) - t) <= 1e-6 for env, t in zip(scope.envs, targets, strict=True))
            out.append((cost + 1.5 + number_cost(c), rule if exact else Money(rule)))
        if MISS not in col:
            for name, fn in (("min", min), ("max", max)):
                cap = max(targets) if name == "min" else min(targets)
                hit = [t for t in targets if t == cap]
                if len(hit) >= 2 and len(hit) < len(targets):
                    offer(cost + 3 + number_cost(cap), Op(name, e, Const(cap)), [fn(v, cap) for v in col])

    for cost, e, col in scope.nums:
        if not offer(cost, e, col):
            with_constant(cost, e, col)
    pairs = scope.pairs()
    for cost, e, col in pairs:
        if e.op in ("rel", "gap"):
            continue
        if not offer(cost, e, col):
            with_constant(cost + 1, e, col)
    for (ca, a, xa), (cb, b, xb) in itertools.permutations(scope.nums[:40], 2):
        if MISS in xa or MISS in xb:
            continue
        if str(a) < str(b):
            offer(ca + cb + 2, Op("min", a, b), [min(x, y) for x, y in zip(xa, xb, strict=True)])
            offer(ca + cb + 2, Op("max", a, b), [max(x, y) for x, y in zip(xa, xb, strict=True)])
        # twice the minimum, less what is there
        for sign, op in ((1, "-"), (-1, "+")):
            rest = [t + sign * y for t, y in zip(targets, xb, strict=True)]
            for kind, c in _solve(xa, rest):
                if kind == "*":
                    shown = int(c) if float(c).is_integer() else c
                    rule = Op(op, Op("*", Const(shown), a), b)
                    offer(ca + cb + 2.5 + number_cost(c), rule, column(rule, scope.envs))
        # price - price * percent / 100
        offer(
            ca + cb + 5,
            Op("*", a, Op("-", Const(1), Op("/", b, Const(100)))),
            [x * (1 - y / 100) for x, y in zip(xa, xb, strict=True)],
        )
    if not out:
        for cost, e, col in sorted(pairs, key=lambda p: p[0])[:500]:
            if e.op not in "+-*" or MISS in col:
                continue
            for cn, n, ncol in scope.nums:
                if MISS in ncol:
                    continue
                for op in "+-*":
                    three = Op(op, e, n)
                    offer(cost + cn + 2, three, [_calc(op, x, y) for x, y in zip(col, ncol, strict=True)])
    return out


def _table(scope: Scope, targets: list[Any]) -> list[Priced]:
    out = []
    kinds = {repr(canon(t)) for t in targets}
    if len(kinds) < 2:
        return out
    for cost, e, col in scope.texts:
        if MISS in col:
            continue
        rows: dict[Any, Any] = {}
        if all(same(rows.setdefault(k, t), t) for k, t in zip(col, targets, strict=True)):
            # Each row has to be backed by more than one run, or it is only a copy of the past.
            if len(rows) <= 10 and len(targets) >= 2 * len(rows):
                out.append((cost + 3 + 4.0 * len(rows), Table(e, tuple(sorted(rows.items())))))
    return out


def _choose(scope: Scope, targets: list[Any]) -> list[Priced]:
    """The target is a field of one item of a list: which item, and why that one?"""
    out: list[Priced] = []
    for cost, e, col in scope.lists:
        if MISS in col or not all(v and all(isinstance(i, dict) for i in v) for v in col):
            continue
        for f in col[0][0]:
            chosen = []
            for items, t in zip(col, targets, strict=True):
                hits = [k for k, i in enumerate(items) if f in i and same(i[f], t)]
                if len(hits) != 1:
                    break
                chosen.append(hits[0])
            if len(chosen) != len(targets):
                continue
            for c, p in choose_item(scope, e, col, chosen):
                out.append((cost + c + 1, Field(p, f)))
    return out


def choose_item(scope: Scope, items: Expr, col: list[Any], chosen: list[int]) -> list[Priced]:
    orders: list[tuple[str | None, bool]] = [(None, False)]
    orders += [
        (f, big)
        for f in col[0][0]
        if all(is_num(i.get(f)) or is_date(i.get(f)) for v in col for i in v)
        for big in (False, True)
    ]
    out: list[Priced] = []
    for by, big in orders:
        # Items that would have come first, but were not taken, must have failed the test.
        envs, labels = [], []
        for env, options, k in zip(scope.envs, col, chosen, strict=True):
            for j, item in enumerate(options):
                if j == k:
                    better = True
                elif by is None:
                    better = j < k
                else:
                    a, b = item[by], options[k][by]
                    better = (a > b if big else a < b) or a == b and j < k
                if better:
                    envs.append({**env, "x": item})
                    labels.append(j == k)
        tests = [(0.0, Const(True))] if all(labels) else learn_test(Scope(envs), labels, depth=0)
        extra = 1.0 if by is None else 3.0 + big * 0.5
        out += [(c + extra, Pick(items, t, by, big)) for c, t in tests[:40]]
    return sorted(out, key=lambda o: o[0])[:OPTIONS]


@dataclass(frozen=True)
class When(Expr):
    test: Expr
    yes: Expr
    no: Expr

    def ev(self, env):
        return self.yes.ev(env) if self.test.ev(env) else self.no.ev(env)

    def py(self):
        return f"({self.yes.py()} if {self.test.py()} else {self.no.py()})"


def _branch(scope: Scope, targets: list[Any]) -> list[Priced]:
    """Two rules and a test that says which one applies."""
    n = len(targets)
    if n < 6:
        return []
    groups: list[list[int]] = []
    counts = Counter(repr(canon(t)) for t in targets)
    for key, _ in counts.most_common(3):
        groups.append([i for i, t in enumerate(targets) if repr(canon(t)) == key])
    if all(is_num(t) or isinstance(t, str) for t in targets):
        for _, _, col in scope.nums + scope.texts + scope.dates + scope.pairs()[:400]:
            hit = [i for i in range(n) if same(col[i], targets[i])]
            if len(hit) >= max(3, n // 5) and len(hit) < n:
                groups.append(hit)
    groups.sort(key=len, reverse=True)
    out: list[Priced] = []
    for hit in groups[:8]:
        rest = [i for i in range(n) if i not in set(hit)]
        if len(hit) < 2 or len(rest) < 2:
            continue
        a = _plain(Scope([scope.envs[i] for i in hit]), [targets[i] for i in hit])
        b = learn_value(Scope([scope.envs[i] for i in rest]), [targets[i] for i in rest], branch=len(counts) <= 4)
        if not a or not b:
            continue
        labels = [i in set(hit) for i in range(n)]
        tests = learn_test(scope, labels)
        a.sort(key=lambda o: o[0])
        for ct, t in tests[:60]:
            out.append((ct + a[0][0] + b[0][0] + 2, When(t, a[0][1], b[0][1])))
        if tests:
            for ca, ea in a[1:20]:
                out.append((tests[0][0] + ca + b[0][0] + 2, When(tests[0][1], ea, b[0][1])))
            for cb, eb in b[1:20]:
                out.append((tests[0][0] + a[0][0] + cb + 2, When(tests[0][1], a[0][1], eb)))
    return out


def as_hole(options: list[Priced], label: str) -> Hole | None:
    return Hole(options, label) if options else None
