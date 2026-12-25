"""Learns text rules from examples, in the style of FlashFill (Gulwani, 2011).

A rule joins pieces. A piece is fixed text or something cut out of an input. Many different rules fit the same
examples, so `learn_text` returns the cheapest few hundred of them, not just one. Where they give different
answers on a new input, the examples did not settle the question.
"""

from __future__ import annotations

import heapq
import itertools
import re
from dataclasses import dataclass
from typing import Any

from . import helpers as h
from .expr import Const, Expr, Path

MAX_TEXT = 160
MAX_STATES = 6000


# --- pieces -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Spot:
    """A place in a text: a fixed offset, or the nth border between two kinds of characters."""

    before: str = ""
    after: str = ""
    nth: int = 1
    offset: int | None = None

    def at(self, text: str) -> int:
        if self.offset is not None:
            k = self.offset if self.offset >= 0 else len(text) + self.offset + 1
            if not 0 <= k <= len(text):
                raise h.NotCovered(f"text {text!r} is shorter than usual")
            return k
        return h.spot(text, self.before, self.after, self.nth)

    def py(self, text: str) -> str:
        if self.offset is not None:
            return str(self.offset)
        args = [text]
        if self.before:
            args.append(f"before={self.before!r}")
        if self.after:
            args.append(f"after={self.after!r}")
        if self.nth != 1:
            args.append(f"nth={self.nth}")
        return f"spot({', '.join(args)})"


@dataclass(frozen=True)
class Cut(Expr):
    src: Expr
    start: Spot
    end: Spot

    def ev(self, env):
        t = self.src.ev(env)
        return h.cut(t, self.start.at(t), self.end.at(t))

    def py(self):
        s = self.src.py()
        return f"cut({s}, {self.start.py(s)}, {self.end.py(s)})"


@dataclass(frozen=True)
class Split(Expr):
    src: Expr
    sep: str
    i: int

    def ev(self, env):
        t = self.src.ev(env)
        if self.sep not in t:
            raise h.NotCovered(f"text {t!r} has no {self.sep!r}")
        return h.nth(t.split(self.sep), self.i, t)

    def py(self):
        s = self.src.py()
        return f"nth({s}.split({self.sep!r}), {self.i}, {s})"


@dataclass(frozen=True)
class Token(Expr):
    src: Expr
    kind: str
    i: int

    def ev(self, env):
        t = self.src.ev(env)
        return h.nth(re.findall(h.CLASSES[self.kind], t), self.i, t)

    def py(self):
        s = self.src.py()
        return f"nth(re.findall({h.CLASSES[self.kind]!r}, {s}), {self.i}, {s})"


@dataclass(frozen=True)
class Start(Expr):
    """The first few characters, such as an initial. A negative number takes them from the end."""

    src: Expr
    n: int

    def ev(self, env):
        t = self.src.ev(env)
        if len(t) < abs(self.n):
            raise h.NotCovered(f"text {t!r} is shorter than usual")
        return t[: self.n] if self.n > 0 else t[self.n :]

    def py(self):
        return f"{self.src.py()}[{':' + str(self.n) if self.n > 0 else str(self.n) + ':'}]"


@dataclass(frozen=True)
class Case(Expr):
    src: Expr
    how: str  # lower, upper, title or capitalize

    def ev(self, env):
        return getattr(self.src.ev(env), self.how)()

    def py(self):
        return f"{self.src.py()}.{self.how}()"


@dataclass(frozen=True)
class DatePart(Expr):
    src: Expr
    fmt: str
    part: str

    def ev(self, env):
        return h.date_part(self.src.ev(env), self.fmt, self.part)

    def py(self):
        return f"date_part({self.src.py()}, {self.fmt!r}, {self.part!r})"


@dataclass(frozen=True)
class NumberText(Expr):
    src: Expr
    decimals: int
    commas: bool

    def ev(self, env):
        return h.number_text(self.src.ev(env), self.decimals, self.commas)

    def py(self):
        return f"number_text({self.src.py()}, {self.decimals}{', commas=True' if self.commas else ''})"


@dataclass(frozen=True)
class Join(Expr):
    parts: tuple[Expr, ...]

    def ev(self, env):
        return "".join(p.ev(env) for p in self.parts)

    def py(self):
        return " + ".join(p.py() for p in self.parts)


# --- prices, in bits: how surprising a piece is before seeing any example ----------------------------------

TOKENS = ["digits", "letters", "word", "upper", "lower", "space", "^", "$"]
CASES = [("", 0.0), ("lower", 3.0), ("upper", 3.0), ("title", 3.5), ("capitalize", 4.0)]


LETTER = 6.0


def const_cost(s: str) -> float:
    return 2.0 + sum(LETTER if c.isalnum() else 1.5 for c in s)


def spot_cost(s: Spot) -> float:
    if s.offset is not None:
        return 1.0 if s.offset in (0, -1) else 5.0 + 0.5 * min(abs(s.offset), 12)
    cost = 2.0 + 1.2 * (abs(s.nth) - 1) + (0.3 if s.nth < 0 else 0)
    for t in (s.before, s.after):
        cost += 0 if not t else 1.5 if t in h.CLASSES or t in "^$" else 1.0
    return cost


# --- search -------------------------------------------------------------------------------------------


@dataclass
class Piece:
    values: tuple[str, ...]
    cost: float
    variants: list[tuple[float, Expr]]  # several ways to cut the same pieces out of these examples


def _spots(texts: list[str]) -> dict[tuple[int, ...], list[tuple[float, Spot]]]:
    """All describable places, grouped by where they land in the examples."""
    marks = [c for c in dict.fromkeys(texts[0]) if not c.isalnum() and not c.isspace()]
    marks = [c for c in marks if all(c in t for t in texts)][:10]
    tokens = [""] + TOKENS + marks
    found: dict[tuple[int, ...], list[tuple[float, Spot]]] = {}

    def add(s: Spot, places: tuple[int, ...]) -> None:
        found.setdefault(places, []).append((spot_cost(s), s))

    for k in range(min(min(map(len, texts)), 24) + 1):
        add(Spot(offset=k), tuple(k for _ in texts))
        add(Spot(offset=-k - 1), tuple(len(t) - k for t in texts))
    for a, b in itertools.product(tokens, tokens):
        if not a and not b or a == "$" or b == "^" or a == "^" and not b or b == "$" and not a:
            continue
        lists = [h._boundaries(t, a, b) for t in texts]
        n = min(map(len, lists))
        for c in range(1, min(n, 7) + 1):
            add(Spot(a, b, c), tuple(x[c - 1] for x in lists))
            add(Spot(a, b, -c), tuple(x[-c] for x in lists))
    for group in found.values():
        group.sort(key=lambda p: p[0])
        del group[6:]
    return found


def _pieces(src: Expr, texts: list[str], targets: list[str], src_cost: float) -> list[Piece]:
    raw: dict[tuple[str, ...], list[tuple[float, Expr]]] = {}
    lowered = [t.lower() for t in targets]

    varied = len(set(texts)) > 1

    def offer(values: tuple[str, ...], cost: float, e: Expr) -> None:
        if varied and len(set(values)) == 1:
            # The source changes from run to run but this piece never does: more likely fixed text.
            cost += min(8.0, 1.5 * (len(values) - 1))
        if not all(v and v.lower() in t for v, t in zip(values, lowered, strict=True)):
            return
        for how, extra in CASES:
            vs = tuple(getattr(v, how)() for v in values) if how else values
            if how and vs == values:
                continue
            if all(v in t for v, t in zip(vs, targets, strict=True)):
                raw.setdefault(vs, []).append((cost + extra, Case(e, how) if how else e))

    spots = _spots(texts)
    places = list(spots.items())
    for pa, ga in places:
        for pb, gb in places:
            if any(a >= b for a, b in zip(pa, pb, strict=True)):
                continue
            values = tuple(t[a:b] for t, a, b in zip(texts, pa, pb, strict=True))
            if not all(v.lower() in t for v, t in zip(values, lowered, strict=True)):
                continue
            for (ca, sa), (cb, sb) in [(x, gb[0]) for x in ga] + [(ga[0], y) for y in gb[1:]]:
                offer(values, src_cost + 2 + ca + cb, Cut(src, sa, sb))

    def part(values: tuple[str, ...], cost: float, e: Expr) -> None:
        offer(values, cost, e)
        for n in (1, 2, 3, -4, -3, -2):
            if all(len(v) >= abs(n) for v in values):
                offer(tuple(v[:n] if n > 0 else v[n:] for v in values), cost + 2.5, Start(e, n))

    part(tuple(texts), src_cost + 0.5, src)
    for sep in sorted({c for c in texts[0] if not c.isalnum()}):
        cols = [t.split(sep) for t in texts]
        n = min(map(len, cols))
        for i in range(min(n, 8)) if n > 1 else []:
            part(tuple(c[i] for c in cols), src_cost + 3 + i * 0.7, Split(src, sep, i))
            part(tuple(c[-1 - i] for c in cols), src_cost + 3.3 + i * 0.7, Split(src, sep, -1 - i))
    for kind in ("digits", "letters", "word"):
        cols = [re.findall(h.CLASSES[kind], t) for t in texts]
        for i in range(min(min(map(len, cols)), 8)):
            part(tuple(c[i] for c in cols), src_cost + 3 + i * 0.7, Token(src, kind, i))
            part(tuple(c[-1 - i] for c in cols), src_cost + 3.3 + i * 0.7, Token(src, kind, -1 - i))
    for fmt in h.DATE_FORMATS:
        days = [h.parse_date(t, fmt) for t in texts]
        if all(days):
            for part, fn in h.DATE_PARTS.items():
                offer(tuple(fn(d) for d in days), src_cost + 5, DatePart(src, fmt, part))
    if all(h.NUMBER.match(t) for t in texts):
        for d, commas in itertools.product(range(4), (False, True)):
            offer(
                tuple(h.number_text(t, d, commas) for t in texts),
                src_cost + 6 + 2 * commas,
                NumberText(src, d, commas),
            )
    out = []
    for values, variants in raw.items():
        variants.sort(key=lambda v: v[0])
        out.append(Piece(values, variants[0][0], variants[:12]))
    return out


def learn_text(
    targets: list[str],
    sources: dict[Expr, list[str]],
    keep: int = 60,
    limit: int = 400,
) -> list[tuple[float, Expr]]:
    """The cheapest text rules that give every target from its sources, as (cost, rule) pairs."""
    if not targets or any(not isinstance(t, str) or not t or len(t) > MAX_TEXT for t in targets):
        return []
    # Examples that repeat add nothing and slow the search down.
    seen, rows = set(), []
    for i, t in enumerate(targets):
        key = (t, tuple(v[i] for v in sources.values()))
        if key not in seen:
            seen.add(key)
            rows.append(i)
    rows = sorted(rows, key=lambda i: len(targets[i]))[:12]
    goal = [targets[i] for i in rows]
    pieces: list[Piece] = []
    for src, values in sources.items():
        texts = [values[i] for i in rows]
        if all(isinstance(t, str) and 0 < len(t) <= MAX_TEXT for t in texts):
            base = 1.0 if len(sources) == 1 else 1.0 + min(3.0, len(sources) * 0.4)
            pieces += _pieces(src, texts, goal, base)
    by_first: dict[str, list[Piece]] = {}
    for p in pieces:
        by_first.setdefault(p.values[0][0], []).append(p)

    # Best-first search over how far each target has been written. The first `keep` arrivals are the cheapest rules.
    end = tuple(len(t) for t in goal)
    tie = itertools.count()
    heap: list[Any] = [(0.0, next(tie), (0,) * len(goal), ())]
    pops: dict[tuple[int, ...], int] = {}
    finished: list[tuple[float, tuple[Any, ...]]] = []
    steps = 0
    while heap and len(finished) < keep and steps < MAX_STATES:
        cost, _, state, parts = heapq.heappop(heap)
        if finished and cost > finished[0][0] + 14:
            break
        if state == end:
            finished.append((cost, parts))
            continue
        if pops.get(state, 0) >= keep:
            continue
        pops[state] = pops.get(state, 0) + 1
        steps += 1
        if any(s == e for s, e in zip(state, end, strict=True)):
            continue
        join = 1.0 if parts else 0.0
        for p in by_first.get(goal[0][state[0]], ()):
            if all(t.startswith(v, s) for t, v, s in zip(goal, p.values, state, strict=True)):
                nxt = tuple(s + len(v) for s, v in zip(state, p.values, strict=True))
                heapq.heappush(heap, (cost + p.cost + join, next(tie), nxt, (*parts, p)))
        if not (parts and isinstance(parts[-1], str)):
            n = 0
            while all(s + n < e for s, e in zip(state, end, strict=True)):
                c = goal[0][state[0] + n]
                if any(t[s + n] != c for t, s in zip(goal, state, strict=True)):
                    break
                n += 1
                text = goal[0][state[0] : state[0] + n]
                nxt = tuple(s + n for s in state)
                heapq.heappush(heap, (cost + const_cost(text) + join, next(tie), nxt, (*parts, text)))

    out: dict[Expr, float] = {}

    def build(parts: list[Expr]) -> Expr:
        return parts[0] if len(parts) == 1 else Join(tuple(parts))

    for cost, parts in finished:
        base = [Const(p) if isinstance(p, str) else p.variants[0][1] for p in parts]
        out.setdefault(build(base), cost)
        for i, p in enumerate(parts):
            if isinstance(p, Piece):
                for c, e in p.variants[1:]:
                    out.setdefault(build(base[:i] + [e] + base[i + 1 :]), cost + c - p.cost)
    # The search used at most 12 rows, so the rules still have to pass on all of them.
    good = []
    envs = [
        {s.root: v[i] for s, v in sources.items() if isinstance(s, Path) and not s.keys} for i in range(len(targets))
    ]
    plain = all(isinstance(s, Path) and not s.keys for s in sources)
    for e, c in sorted(out.items(), key=lambda x: x[1])[:limit]:
        if plain and len(rows) < len(targets):
            try:
                if any(e.ev(env) != t for env, t in zip(envs, targets, strict=True)):
                    continue
            except h.NotCovered:
                continue
        good.append((c, e))
    return good
