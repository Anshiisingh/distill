"""Expressions: how one value is worked out from what is already known."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, fields
from typing import Any

from . import helpers as h
from .helpers import NotCovered

Env = dict[str, Any]

# Names that the written code fetches only when it needs them, as `customer()` instead of `customer`.
ON_DEMAND: ContextVar[frozenset[str]] = ContextVar("on_demand", default=frozenset())


def extend(env: Env, **more: Any) -> Env:
    """The same facts plus a few more. Works for plain dicts and for facts that are read on demand."""
    return env.extend(more) if hasattr(env, "extend") else {**env, **more}


class Expr:
    def ev(self, env: Env) -> Any:
        raise NotImplementedError

    def py(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.py()

    def roots(self) -> set[str]:
        """The names this expression looks at."""
        out = {self.root} if isinstance(self, Path) else set()
        for f in fields(self):  # type: ignore[arg-type]
            v = getattr(self, f.name)
            for e in v if isinstance(v, tuple) else (v,):
                if isinstance(e, Expr):
                    out |= e.roots()
        return out


@dataclass(frozen=True)
class Const(Expr):
    value: Any

    def ev(self, env):
        return self.value

    def py(self):
        return repr(self.value)


@dataclass(frozen=True)
class Path(Expr):
    root: str
    keys: tuple[Any, ...] = ()

    def ev(self, env):
        if self.root not in env:
            raise NotCovered(f"{self.root} is not known here")
        return h.get(env[self.root], *self.keys)

    def py(self):
        root = f"{self.root}()" if self.root in ON_DEMAND.get() else self.root
        return root + "".join(f"[{k!r}]" for k in self.keys)


def _num(x: Any) -> float:
    if isinstance(x, bool) or not isinstance(x, int | float):
        raise NotCovered(f"{x!r} is not a number")
    return x


@dataclass(frozen=True)
class Op(Expr):
    """Arithmetic on two values."""

    op: str
    a: Expr
    b: Expr

    def ev(self, env):
        a, b = self.a.ev(env), self.b.ev(env)
        if self.op == "days":
            return h.days_between(a, b)
        if self.op == "add_days":
            return h.add_days(a, b)
        a, b = _num(a), _num(b)
        if self.op == "+":
            return a + b
        if self.op == "-":
            return a - b
        if self.op == "*":
            return a * b
        if self.op == "min":
            return min(a, b)
        if self.op == "max":
            return max(a, b)
        if self.op == "gap":
            return abs(a - b)
        if b == 0:
            raise NotCovered("division by zero")
        return abs(a - b) / b if self.op == "rel" else a / b

    def py(self):
        a, b = self.a.py(), self.b.py()
        if self.op in "+-*/":
            wa = f"({a})" if isinstance(self.a, Op) and self.a.op in "+-*/" else a
            wb = f"({b})" if isinstance(self.b, Op) and self.b.op in "+-*/" else b
            return f"{wa} {self.op} {wb}"
        return {
            "days": f"days_between({a}, {b})",
            "add_days": f"add_days({a}, {b})",
            "min": f"min({a}, {b})",
            "max": f"max({a}, {b})",
            "gap": f"abs({a} - {b})",
            "rel": f"abs({a} - {b}) / {b}",
        }[self.op]


@dataclass(frozen=True)
class Money(Expr):
    a: Expr

    def ev(self, env):
        return h.money(_num(self.a.ev(env)))

    def py(self):
        return f"money({self.a.py()})"


@dataclass(frozen=True)
class Agg(Expr):
    """Adds up or counts a list, all of it or the items where a field has one value."""

    how: str  # sum or count
    items: Expr
    field: str | None = None
    key: str | None = None
    value: Any = None

    def ev(self, env):
        items = self.items.ev(env)
        if not isinstance(items, list):
            raise NotCovered("not a list")
        if self.key is not None:
            items = [i for i in items if h.get(i, self.key) == self.value]
        if self.how == "count":
            return len(items)
        return round(sum(_num(h.get(i, self.field) if self.field else i) for i in items), 6)

    def py(self):
        where = f" if x[{self.key!r}] == {self.value!r}" if self.key is not None else ""
        if self.how == "count":
            return f"sum(1 for x in {self.items.py()}{where})" if where else f"len({self.items.py()})"
        inner = f"x[{self.field!r}]" if self.field else "x"
        return f"sum({inner} for x in {self.items.py()}{where})"


@dataclass(frozen=True)
class Table(Expr):
    """A small lookup table. A key that was never seen is handed over, not guessed."""

    key: Expr
    rows: tuple[tuple[Any, Any], ...]

    def ev(self, env):
        return h.lookup(dict(self.rows), self.key.ev(env))

    def py(self):
        return f"lookup({dict(self.rows)!r}, {self.key.py()})"


@dataclass(frozen=True)
class Pick(Expr):
    """The best item of a list that passes a test."""

    items: Expr
    where: Expr
    by: str | None
    largest: bool = False

    def ev(self, env):
        items = self.items.ev(env)
        if not isinstance(items, list):
            raise NotCovered("not a list")
        return h.pick(
            items,
            lambda x: self.where.ev(extend(env, x=x)),
            (lambda x: h.get(x, self.by)) if self.by else None,
            self.largest,
        )

    def py(self):
        by = f", by=lambda x: x[{self.by!r}]" if self.by else ""
        return f"pick({self.items.py()}, lambda x: {self.where.py()}{by}{', largest=True' if self.largest else ''})"


@dataclass(frozen=True)
class Field(Expr):
    a: Expr
    key: str

    def ev(self, env):
        v = self.a.ev(env)
        if v is None:
            raise NotCovered("nothing on the list qualifies")
        return h.get(v, self.key)

    def py(self):
        return f"get({self.a.py()}, {self.key!r})"


# --- tests --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cmp(Expr):
    op: str  # <= < >= > == !=
    a: Expr
    b: Expr

    def ev(self, env):
        a, b = self.a.ev(env), self.b.ev(env)
        if self.op == "==":
            return a == b
        if self.op == "!=":
            return a != b
        a, b = _num(a), _num(b)
        return {"<=": a <= b, "<": a < b, ">=": a >= b, ">": a > b}[self.op]

    def py(self):
        # a - b <= 0 reads better as a <= b
        if isinstance(self.a, Op) and self.a.op == "-" and self.b == Const(0):
            return f"{self.a.a.py()} {self.op} {self.a.b.py()}"
        return f"{self.a.py()} {self.op} {self.b.py()}"


@dataclass(frozen=True)
class Known(Expr):
    """An equality test on a label. A label that was never seen before is handed over."""

    a: Expr
    value: Any
    seen: tuple[Any, ...]
    negate: bool = False

    def ev(self, env):
        v = self.a.ev(env)
        if v not in self.seen:
            raise NotCovered(f"{v!r} was never seen before")
        return (v == self.value) != self.negate

    def py(self):
        return f"{self.a.py()} {'!=' if self.negate else '=='} {self.value!r}"


@dataclass(frozen=True)
class Truth(Expr):
    a: Expr
    negate: bool = False

    def ev(self, env):
        v = self.a.ev(env)
        if not isinstance(v, bool):
            raise NotCovered(f"{v!r} is not yes or no")
        return v != self.negate

    def py(self):
        return f"not {self.a.py()}" if self.negate else self.a.py()


@dataclass(frozen=True)
class Exists(Expr):
    a: Expr
    negate: bool = False

    def ev(self, env):
        return (self.a.ev(env) is not None) != self.negate

    def py(self):
        return f"{self.a.py()} is {'' if self.negate else 'not '}None"


@dataclass(frozen=True)
class Has(Expr):
    """Whether a field is filled in."""

    a: Path
    negate: bool = False

    def ev(self, env):
        v = env.get(self.a.root)
        for k in self.a.keys:
            v = v.get(k) if isinstance(v, dict) else None
        return (v is not None) != self.negate

    def py(self):
        root = f"{self.a.root}()" if self.a.root in ON_DEMAND.get() else self.a.root
        inner = root + "".join(f".get({k!r})" for k in self.a.keys)
        return f"{inner} is {'' if self.negate else 'not '}None"


@dataclass(frozen=True)
class Both(Expr):
    op: str  # and / or; the second part is only looked at when needed
    a: Expr
    b: Expr

    def ev(self, env):
        a = self.a.ev(env)
        if self.op == "and":
            return a and self.b.ev(env)
        return a or self.b.ev(env)

    def py(self):
        def wrap(e: Expr) -> str:
            return f"({e.py()})" if isinstance(e, Both) and e.op != self.op else e.py()

        return f"{wrap(self.a)} {self.op} {wrap(self.b)}"
